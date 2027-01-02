#!/usr/bin/env python3
"""
Living Mind — Per-Adapter Capacity Curve Benchmark Harness (Track W105)

Builds a reproducible 10K / 50K / 200K / 800K word capacity-curve benchmark from a
local long book (default: King James Bible text in data_factory/knowledge/).

Design guarantees:
  - Training slices are deterministic whitespace-word prefixes [0 : tier_words).
  - Held-out splits live in a reserved tail after a guard gap beyond the largest tier,
    so held-out text is NEVER inside ANY tier's training slice.
  - Each tier receives its own non-overlapping held-out word range, and each
    held-out window is additionally screened for zero shared 12-grams with that
    tier's training slice.
  - Evaluation items are deterministic seeded verbatim continuation prompts built
    only from held-out text; grading is exact containment + token F1/recall.
  - --dry-run runs on CPU only, imports ZERO MLX/GPU modules, validates slicing,
    word counts, split disjointness, and JSON/Markdown report formatting, and
    writes no default output files.
  - --eval-mode base|lora|compare is wired to LivingBrain + StudyEngine +
    OneModelGPULease for later GPU runs (never executed by --dry-run).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BOOK_PATH = BASE_DIR / "data_factory" / "knowledge" / "king_james_bible.txt"
DEFAULT_OUT_DIR = BASE_DIR / "results"
DEFAULT_TIERS: tuple[int, ...] = (10_000, 50_000, 200_000, 800_000)
WORD_RE = re.compile(r"\S+")
TOKEN_RE = re.compile(r"[a-z0-9]+")
ALNUM_EDGE_RE = re.compile(r"^[^a-z0-9]+|[^a-z0-9]+$")
GUTENBERG_START_RE = re.compile(
    r"\*\*\*\s*START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE
)
GUTENBERG_END_RE = re.compile(
    r"\*\*\*\s*END OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE
)
SCHEMA_VERSION = 1
REQUIRED_REPORT_KEYS = (
    "benchmark",
    "schema_version",
    "dry_run",
    "config",
    "book",
    "tiers",
    "checks",
)


def _display_path(path: Path) -> str:
    """Return a repo-relative or basename display path (never a machine absolute path)."""
    try:
        rel = path.resolve().relative_to(BASE_DIR)
        return rel.as_posix()
    except ValueError:
        return path.name


def _strip_gutenberg(raw_text: str) -> tuple[str, bool]:
    """Strip Project Gutenberg wrapper locally so dry-run never imports living_mind."""
    start = GUTENBERG_START_RE.search(raw_text)
    end = GUTENBERG_END_RE.search(raw_text)
    s_idx = start.end() if start else 0
    e_idx = end.start() if end else len(raw_text)
    body = raw_text[s_idx:e_idx].strip()
    changed = body != raw_text.strip()
    return body, changed


def _word_index(text: str) -> tuple[list[str], list[int], list[int]]:
    words: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for match in WORD_RE.finditer(text):
        words.append(match.group(0))
        starts.append(match.start())
        ends.append(match.end())
    return words, starts, ends


def _norm_word(word: str) -> str:
    cleaned = ALNUM_EDGE_RE.sub("", word.lower())
    return cleaned or word.lower()


def _ngram_set(tokens: list[str], start: int, end: int, n: int = 12) -> set[tuple[str, ...]]:
    stop = end - n + 1
    if stop <= start:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(start, stop)}


def _overlap_len(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def _score_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def grade_continuation(output: str, target: str) -> dict[str, Any]:
    """Deterministic verbatim continuation scoring."""
    gen_tokens = _score_tokens(output)
    tgt_tokens = _score_tokens(target)
    gen_str = " ".join(gen_tokens)
    tgt_str = " ".join(tgt_tokens)
    exact_contains = bool(tgt_str) and tgt_str in gen_str
    if tgt_tokens and gen_tokens:
        common = Counter(tgt_tokens) & Counter(gen_tokens)
        overlap = sum(common.values())
        precision = overlap / len(gen_tokens)
        recall = overlap / len(tgt_tokens)
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    else:
        recall = 0.0
        f1 = 0.0
    return {
        "exact_contains": bool(exact_contains),
        "token_f1": round(f1, 4),
        "token_recall": round(recall, 4),
        "gen_tokens": len(gen_tokens),
        "target_tokens": len(tgt_tokens),
    }


def aggregate_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n_items": 0,
            "exact_contains_rate": 0.0,
            "mean_token_f1": 0.0,
            "mean_token_recall": 0.0,
        }
    return {
        "n_items": n,
        "exact_contains_rate": round(sum(1 for r in rows if r["scores"]["exact_contains"]) / n, 4),
        "mean_token_f1": round(sum(float(r["scores"]["token_f1"]) for r in rows) / n, 4),
        "mean_token_recall": round(sum(float(r["scores"]["token_recall"]) for r in rows) / n, 4),
    }


def build_tier_slices(
    text: str,
    tiers: tuple[int, ...],
    seed: int,
    items_per_tier: int,
    words_per_item: int,
    prompt_words: int,
    holdout_words_per_tier: int,
    gap_words: int,
    book_title: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically slice training prefixes and non-overlapping held-out splits."""
    if prompt_words < 1 or prompt_words >= words_per_item:
        raise ValueError("prompt_words must be >= 1 and < words_per_item")
    if items_per_tier < 1:
        raise ValueError("items_per_tier must be >= 1")
    if holdout_words_per_tier < items_per_tier * words_per_item:
        raise ValueError("holdout_words_per_tier must be >= items_per_tier * words_per_item")

    words, starts, ends = _word_index(text)
    total_words = len(words)
    max_tier = max(tiers)
    if total_words < max_tier + gap_words:
        raise ValueError(
            f"Book has {total_words} words, insufficient for max tier {max_tier} plus gap {gap_words}"
        )

    tail_after_gap = total_words - max_tier - gap_words
    min_holdout = items_per_tier * words_per_item
    if tail_after_gap < len(tiers) * min_holdout:
        raise ValueError(
            f"Book has only {tail_after_gap} tail words after tier {max_tier} + gap {gap_words}; "
            f"need at least {len(tiers) * min_holdout} for {len(tiers)} non-overlapping held-out splits"
        )
    available_per_tier = tail_after_gap // len(tiers)
    requested_holdout = max(holdout_words_per_tier, min_holdout)
    effective_holdout = (min(requested_holdout, available_per_tier) // words_per_item) * words_per_item
    blocks_per_tier = effective_holdout // words_per_item
    if blocks_per_tier < items_per_tier:
        raise ValueError(
            f"Only {blocks_per_tier} held-out blocks per tier fit; need {items_per_tier}"
        )

    norm_tokens = [_norm_word(w) for w in words]
    slices: list[dict[str, Any]] = []
    holdout_cursor = max_tier + gap_words

    for tier in tiers:
        train_text = text[starts[0] : ends[tier - 1]]
        train_actual = len(WORD_RE.findall(train_text))
        holdout_start = holdout_cursor
        holdout_end = holdout_start + effective_holdout
        holdout_cursor = holdout_end
        holdout_text = text[starts[holdout_start] : ends[holdout_end - 1]]
        holdout_actual = len(WORD_RE.findall(holdout_text))

        train_ngrams = _ngram_set(norm_tokens, 0, tier, 12)
        rng = random.Random(seed + tier)
        block_order = list(range(blocks_per_tier))
        rng.shuffle(block_order)

        selected_blocks: list[int] = []
        skipped_overlap = 0
        for block_idx in block_order:
            w_start = holdout_start + block_idx * words_per_item
            w_end = w_start + words_per_item
            block_ngrams = _ngram_set(norm_tokens, w_start, w_end, 12)
            if block_ngrams & train_ngrams:
                skipped_overlap += 1
                continue
            selected_blocks.append(block_idx)
            if len(selected_blocks) == items_per_tier:
                break
        if len(selected_blocks) < items_per_tier:
            raise RuntimeError(
                f"Tier {tier}: only {len(selected_blocks)}/{items_per_tier} held-out blocks "
                f"had zero 12-gram overlap with the training slice"
            )

        items: list[dict[str, Any]] = []
        for item_idx, block_idx in enumerate(selected_blocks):
            w_start = holdout_start + block_idx * words_per_item
            context_end = w_start + prompt_words
            w_end = w_start + words_per_item
            context_tokens = words[w_start:context_end]
            target_tokens = words[context_end:w_end]
            context_text = " ".join(context_tokens)
            target_text = " ".join(target_tokens)
            prompt = (
                f"Complete the following passage verbatim from '{book_title}'. "
                f"Reply with only the continuation ({len(target_tokens)} words), no commentary.\n\n"
                f"{context_text}"
            )
            items.append(
                {
                    "id": f"t{tier}_i{item_idx:02d}",
                    "block_index": block_idx,
                    "word_start": w_start,
                    "word_end": w_end,
                    "context_word_start": w_start,
                    "context_word_end": context_end,
                    "target_word_start": context_end,
                    "target_word_end": w_end,
                    "context_word_count": len(context_tokens),
                    "target_word_count": len(target_tokens),
                    "context": context_text,
                    "target": target_text,
                    "prompt": prompt,
                }
            )

        lexical_overlap_items = sum(
            len(_ngram_set(norm_tokens, it["word_start"], it["word_end"], 12) & train_ngrams)
            for it in items
        )
        # Build capacity-measuring IN-TIER probes (facts inside [0, tier) that the tier adapter actually studied):
        #   1. `anchor_items`: fixed probes from [0, min(tiers)) to measure dilution as tier grows 10K -> 800K.
        #   2. `coverage_items`: evenly spaced probes across [0, tier) to measure full-span recall.
        #   3. `items` (retained as `negative_control_items`): disjoint tail passages after max(tiers)+gap to measure OOD drift.
        min_tier = min(tiers)
        target_len = words_per_item - prompt_words
        anchor_items: list[dict[str, Any]] = []
        anchor_stride = max(words_per_item, min_tier // max(items_per_tier, 1))
        for idx in range(items_per_tier):
            a_start = min(idx * anchor_stride + 64, max(0, min_tier - words_per_item))
            a_ctx_end = a_start + prompt_words
            a_end = a_start + words_per_item
            a_ctx = " ".join(words[a_start:a_ctx_end])
            a_tgt = " ".join(words[a_ctx_end:a_end])
            anchor_items.append(
                {
                    "id": f"t{tier}_anchor_{idx:02d}",
                    "probe_kind": "in_tier_anchor",
                    "word_start": a_start,
                    "word_end": a_end,
                    "context_word_count": prompt_words,
                    "target_word_count": target_len,
                    "context": a_ctx,
                    "target": a_tgt,
                    "prompt": (
                        f"Closed-book recall from '{book_title}' (no RAG). "
                        f"Continue the next {target_len} words following this passage, no commentary:\n\n{a_ctx}"
                    ),
                }
            )

        coverage_items: list[dict[str, Any]] = []
        cov_stride = max(words_per_item, tier // max(items_per_tier, 1))
        for idx in range(items_per_tier):
            c_start = min(idx * cov_stride + 32, max(0, tier - words_per_item))
            c_ctx_end = c_start + prompt_words
            c_end = c_start + words_per_item
            c_ctx = " ".join(words[c_start:c_ctx_end])
            c_tgt = " ".join(words[c_ctx_end:c_end])
            coverage_items.append(
                {
                    "id": f"t{tier}_cov_{idx:02d}",
                    "probe_kind": "in_tier_coverage",
                    "word_start": c_start,
                    "word_end": c_end,
                    "context_word_count": prompt_words,
                    "target_word_count": target_len,
                    "context": c_ctx,
                    "target": c_tgt,
                    "prompt": (
                        f"Closed-book recall from '{book_title}' (no RAG). "
                        f"Continue the next {target_len} words following this passage, no commentary:\n\n{c_ctx}"
                    ),
                }
            )

        slices.append(
            {
                "tier_words": tier,
                "train_word_start": 0,
                "train_word_end": tier,
                "train_word_count": tier,
                "train_word_count_actual": train_actual,
                "holdout_word_start": holdout_start,
                "holdout_word_end": holdout_end,
                "holdout_word_count": effective_holdout,
                "holdout_word_count_actual": holdout_actual,
                "holdout_blocks_total": blocks_per_tier,
                "holdout_blocks_selected": len(selected_blocks),
                "blocks_skipped_lexical_overlap": skipped_overlap,
                "lexical_overlap_12grams_with_train": lexical_overlap_items,
                "anchor_items": anchor_items,
                "coverage_items": coverage_items,
                "items": items,  # Disjoint tail negative-control items (unseen text drift check)
                "evaluation": None,
                "train_text": train_text,
            }
        )

    meta = {
        "total_words": total_words,
        "max_tier_words": max_tier,
        "gap_words": gap_words,
        "holdout_words_per_tier_requested": holdout_words_per_tier,
        "holdout_words_per_tier_effective": effective_holdout,
        "holdout_region_start": max_tier + gap_words,
        "holdout_region_end": holdout_cursor,
        "tail_after_gap": tail_after_gap,
    }
    return slices, meta


def verify_slices(slices: list[dict[str, Any]], tiers: tuple[int, ...]) -> dict[str, bool]:
    """Verify word counts, non-overlap, item containment, and lexical separation."""
    checks: dict[str, bool] = {}
    checks["all_tiers_present_in_order"] = [s["tier_words"] for s in slices] == list(tiers)
    checks["all_tier_train_word_counts_match"] = all(
        s["train_word_count"] == s["tier_words"] == s["train_word_count_actual"] for s in slices
    )
    checks["all_holdout_word_counts_match"] = all(
        s["holdout_word_count"] == s["holdout_word_count_actual"]
        and s["holdout_word_end"] > s["holdout_word_start"]
        for s in slices
    )

    train_intervals = [(0, tier) for tier in tiers]
    holdout_intervals = [(s["holdout_word_start"], s["holdout_word_end"]) for s in slices]
    holdout_disjoint_from_train = True
    for hs, he in holdout_intervals:
        for ts, te in train_intervals:
            if _overlap_len(hs, he, ts, te) > 0:
                holdout_disjoint_from_train = False
    checks["holdout_splits_disjoint_from_all_train_slices"] = holdout_disjoint_from_train

    pairwise_disjoint = True
    for i in range(len(holdout_intervals)):
        for j in range(i + 1, len(holdout_intervals)):
            if _overlap_len(*holdout_intervals[i], *holdout_intervals[j]) > 0:
                pairwise_disjoint = False
    checks["holdout_splits_pairwise_disjoint"] = pairwise_disjoint

    items_within_chunk = True
    items_pairwise_disjoint = True
    item_counts_ok = True
    lexical_zero = True
    literal_absent = True
    word_parts_ok = True
    for s in slices:
        hs, he = s["holdout_word_start"], s["holdout_word_end"]
        items = s["items"]
        if not items or s["holdout_blocks_selected"] != len(items):
            item_counts_ok = False
        spans = [(it["word_start"], it["word_end"]) for it in items]
        for it in items:
            if it["word_start"] < hs or it["word_end"] > he or it["word_end"] <= it["word_start"]:
                items_within_chunk = False
            if it["word_start"] >= it["target_word_start"] or it["word_end"] <= it["target_word_start"]:
                word_parts_ok = False
            if (
                it["context_word_end"] - it["context_word_start"]
                + it["target_word_end"] - it["target_word_start"]
                != it["word_end"] - it["word_start"]
            ):
                word_parts_ok = False
            if it["target"] and it["target"] in s["train_text"]:
                literal_absent = False
            if it["context"] and it["context"] in s["train_text"]:
                literal_absent = False
        for i in range(len(spans)):
            for j in range(i + 1, len(spans)):
                if _overlap_len(*spans[i], *spans[j]) > 0:
                    items_pairwise_disjoint = False
        if s["lexical_overlap_12grams_with_train"] != 0:
            lexical_zero = False
    checks["all_tiers_have_requested_item_count"] = item_counts_ok
    checks["items_inside_own_holdout_chunk"] = items_within_chunk
    checks["items_pairwise_disjoint_within_tier"] = items_pairwise_disjoint
    checks["item_context_and_target_partition_window"] = word_parts_ok
    checks["lexical_12gram_overlap_with_tier_train_zero"] = lexical_zero
    checks["item_text_literally_absent_from_train_text"] = literal_absent

    all_prompts = [it["prompt"] for s in slices for it in s["items"]]
    checks["all_eval_prompts_unique"] = len(all_prompts) == len(set(all_prompts))
    return checks


def _tier_report_view(s: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in s.items() if k != "train_text"}


def build_report(
    *,
    dry_run: bool,
    args: argparse.Namespace,
    slices: list[dict[str, Any]],
    meta: dict[str, Any],
    book_meta: dict[str, Any],
    checks: dict[str, bool],
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "benchmark": "living_mind_capacity_curve",
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": bool(dry_run),
        "status": "dry_run_validated" if dry_run else "evaluation_pending",
        "config": {
            "tiers": list(DEFAULT_TIERS),
            "seed": args.seed,
            "items_per_tier": args.items_per_tier,
            "words_per_item": args.words_per_item,
            "prompt_words": args.prompt_words,
            "holdout_words_per_tier": meta["holdout_words_per_tier_effective"],
            "gap_words": meta["gap_words"],
            "eval_mode": args.eval_mode,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "lobe_rank": args.lobe_rank,
            "lobe_scale": args.lobe_scale,
            "lobe_learning_rate": args.lobe_learning_rate,
        },
        "book": book_meta,
        "slicing": meta,
        "tiers": [_tier_report_view(s) for s in slices],
        "evaluation_summary": None,
        "checks": dict(checks),
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    mode = report["config"]["eval_mode"]
    header_kind = "Dry Run" if report["dry_run"] else f"Evaluation ({mode})"
    lines: list[str] = [
        f"# Living Mind Capacity Curve — {header_kind}",
        "",
        f"- **Book:** `{report['book']['display_path']}` ({report['book']['total_words']:,} words, "
        f"Gutenberg stripped: {report['book']['gutenberg_stripped']})",
        f"- **Seed:** {report['config']['seed']} | **Items per tier:** {report['config']['items_per_tier']} | "
        f"**Words per item:** {report['config']['words_per_item']} "
        f"(context {report['config']['prompt_words']} + target "
        f"{report['config']['words_per_item'] - report['config']['prompt_words']})",
        f"- **Held-out chunk per tier:** {report['config']['holdout_words_per_tier']} words | "
        f"**Gap after max tier:** {report['config']['gap_words']} words",
        f"- **Dry run:** {report['dry_run']} | **Status:** {report['status']} | "
        f"**Generated (UTC):** {report['generated_at_utc']}",
        "",
        "## Tier Slicing",
        "",
    ]
    evaluated = any(t.get("evaluation") for t in report["tiers"])
    if evaluated:
        if mode == "lora":
            lines.append(
                "| Tier (words) | Train words | Hold-out words | Hold-out range | Items | "
                "Lobe exact % | Lobe F1 | Lobe recall |"
            )
            lines.append("| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |")
        elif mode == "compare":
            lines.append(
                "| Tier (words) | Train words | Hold-out words | Hold-out range | Items | "
                "Base exact % | Base F1 | Lobe exact % | Lobe F1 | Delta F1 |"
            )
            lines.append("| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        else:
            lines.append(
                "| Tier (words) | Train words | Hold-out words | Hold-out range | Items | "
                "Base exact % | Base F1 | Base recall |"
            )
            lines.append("| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |")
    else:
        lines.append(
            "| Tier (words) | Train words (verified) | Hold-out words | Hold-out range | Items | "
            "12-gram overlap | Evaluation |"
        )
        lines.append("| ---: | ---: | ---: | :---: | ---: | ---: | :---: |")

    for t in report["tiers"]:
        base = (
            f"| {t['tier_words']:,} | {t['train_word_count_actual']:,} | "
            f"{t['holdout_word_count_actual']:,} | "
            f"[{t['holdout_word_start']:,}, {t['holdout_word_end']:,}) | "
            f"{len(t['items'])} |"
        )
        ev = t.get("evaluation")
        if evaluated and ev:
            if mode == "lora":
                m = ev["lora"]["metrics"]
                lines.append(
                    base
                    + f" {100.0 * m['exact_contains_rate']:.1f}% | {m['mean_token_f1']:.3f} | "
                    f"{m['mean_token_recall']:.3f} |"
                )
            elif mode == "compare":
                mb = ev["base"]["metrics"]
                ml = ev["lora"]["metrics"]
                lines.append(
                    base
                    + f" {100.0 * mb['exact_contains_rate']:.1f}% | {mb['mean_token_f1']:.3f} | "
                    f"{100.0 * ml['exact_contains_rate']:.1f}% | {ml['mean_token_f1']:.3f} | "
                    f"{ml['mean_token_f1'] - mb['mean_token_f1']:+.3f} |"
                )
            else:
                m = ev["base"]["metrics"]
                lines.append(
                    base
                    + f" {100.0 * m['exact_contains_rate']:.1f}% | {m['mean_token_f1']:.3f} | "
                    f"{m['mean_token_recall']:.3f} |"
                )
        else:
            lines.append(base + f" {t['lexical_overlap_12grams_with_train']} | dry-run / not run |")

    lines.extend(["", "## Verification Checks", ""])
    for name, ok in report["checks"].items():
        lines.append(f"- [{'x' if ok else ' '}] `{name}`: {ok}")

    lines.extend(
        [
            "",
            "## Method Notes",
            "",
            "- Training slice for each tier is the exact whitespace-word prefix `[0, tier_words)` of the source book.",
            "- All held-out chunks are placed after `max(tiers) + gap_words`, so they are disjoint from every tier's training slice and from each other.",
            "- Every held-out item is screened to share zero normalized 12-grams with its tier's training slice; literal context/target substrings are also verified absent.",
            "- Items are verbatim continuation prompts: the prompt contains the held-out context words and the target is the following held-out words. Scoring is exact normalized containment plus multiset token F1 and recall.",
            "",
        ]
    )
    return "\n".join(lines)


def finalize_report_format(report: dict[str, Any]) -> tuple[str, str]:
    """Validate JSON round-trip and Markdown rendering; return (json_text, markdown_text)."""
    missing = [k for k in REQUIRED_REPORT_KEYS if k not in report]
    if missing:
        raise ValueError(f"Report missing required keys: {missing}")
    json_text = json.dumps(report, indent=2, allow_nan=False)
    roundtrip_ok = json.loads(json_text) == report
    report["checks"]["json_roundtrip_ok"] = bool(roundtrip_ok)

    draft_md = render_markdown(report)
    md_ok = bool(draft_md.strip()) and "Capacity Curve" in draft_md and all(
        f"{t['tier_words']:,}" in draft_md for t in report["tiers"]
    )
    report["checks"]["markdown_rendered"] = bool(md_ok)

    json_text = json.dumps(report, indent=2, allow_nan=False)
    if json.loads(json_text) != report:
        raise ValueError("Report JSON no longer round-trips after format checks")
    markdown_text = render_markdown(report)
    if not markdown_text.strip():
        raise ValueError("Rendered Markdown report is empty")
    return json_text, markdown_text


def evaluate_split(
    brain: Any,
    items: list[dict[str, Any]],
    lobe_weights: Optional[dict[str, float]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    system_prompt = (
        "You are a precise closed-book recall engine. Reply with only the requested "
        "verbatim continuation, with no explanation or preamble."
    )
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for item in items:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": item["prompt"]},
        ]
        item_t0 = time.perf_counter()
        out = brain.generate_text(
            messages,
            lobe_weights=lobe_weights,
            max_tokens=max(1, int(args.max_new_tokens)),
            temp=float(args.temperature),
            enable_thinking=False,
        )
        gen_text = str(out.get("text", ""))
        scores = grade_continuation(gen_text, item["target"])
        rows.append(
            {
                "item_id": item["id"],
                "scores": scores,
                "elapsed_s": round(time.perf_counter() - item_t0, 3),
                "generated_chars": len(gen_text),
            }
        )
    return {
        "metrics": aggregate_scores(rows),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rows": rows,
    }


def run_evaluation(
    slices: list[dict[str, Any]],
    args: argparse.Namespace,
    book_title: str,
) -> dict[str, dict[str, Any]]:
    """GPU evaluation path: imports MLX-backed modules lazily and holds the SHARED OneModelGPULease."""
    # Capture the original shared DATA_DIR BEFORE overriding to work_dir so GPU locking
    # coordinates with any running Living Mind gateway/server (never a throwaway temp lock!).
    shared_data_dir = Path(os.environ.get("LIVING_MIND_DATA", "./data")).expanduser().resolve()
    shared_lock_path = shared_data_dir / "gpu_lease.lock"
    shared_state_path = shared_data_dir / "gpu_lease_state.json"

    work_dir = (
        Path(args.work_dir).expanduser().resolve()
        if args.work_dir
        else Path(tempfile.mkdtemp(prefix="lm_capacity_curve_"))
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    os.environ["LIVING_MIND_DATA"] = str(work_dir)

    from living_mind.brain import LivingBrain
    from living_mind.config import StudyConfig
    from living_mind.gpu_lease import OneModelGPULease
    from living_mind.study_engine import StudyEngine
    from living_mind.vault import ExactVault

    vault = ExactVault(db_path=work_dir / "vault.db")
    brain = LivingBrain()
    engine = StudyEngine(vault, brain)
    lease = OneModelGPULease(lock_path=shared_lock_path, state_path=shared_state_path)
    results: dict[str, dict[str, Any]] = {}

    with lease.acquire(f"capacity_curve_{args.eval_mode}", brain.model_id):
        brain.ensure_loaded()
        for tier in slices:
            tier_label = str(tier["tier_words"])
            book_id = f"capacity_t{tier['tier_words']}_s{args.seed}"
            trained_info: Optional[dict[str, Any]] = None

            if args.eval_mode in ("lora", "compare"):
                train_t0 = time.perf_counter()
                vault.ingest_book(
                    title=f"{book_title} — {tier['tier_words']} word tier",
                    raw_text=tier["train_text"],
                    source_name=f"capacity_{tier['tier_words']}.txt",
                    book_id=book_id,
                )
                cfg_kwargs: dict[str, Any] = {
                    "rank": args.lobe_rank,
                    "scale": args.lobe_scale,
                }
                if args.lobe_learning_rate is not None:
                    cfg_kwargs["learning_rate"] = args.lobe_learning_rate
                job = engine.run_study_sync(book_id, StudyConfig(**cfg_kwargs))
                if job.status == "failed":
                    raise RuntimeError(
                        f"Study job failed for tier {tier['tier_words']}: {job.error}"
                    )
                trained_info = {
                    "book_id": book_id,
                    "study_status": job.status,
                    "study_elapsed_s": round(time.perf_counter() - train_t0, 2),
                    "mastery_pre": job.mastery_pre,
                    "mastery_post": job.mastery_post,
                }

            tier_eval: dict[str, Any] = {}
            in_tier_probes = list(tier.get("anchor_items", [])) + list(tier.get("coverage_items", []))
            if args.eval_mode in ("base", "compare"):
                tier_eval["base"] = evaluate_split(brain, in_tier_probes, None, args)
                tier_eval["base_anchor"] = evaluate_split(brain, tier.get("anchor_items", []), None, args)
                tier_eval["base_negative_control"] = evaluate_split(brain, tier["items"], None, args)
                brain.reset_to_base()
            if args.eval_mode in ("lora", "compare"):
                tier_eval["lora"] = evaluate_split(
                    brain, in_tier_probes, {book_id: 1.0}, args
                )
                tier_eval["lora_anchor"] = evaluate_split(
                    brain, tier.get("anchor_items", []), {book_id: 1.0}, args
                )
                tier_eval["lora_negative_control"] = evaluate_split(
                    brain, tier["items"], {book_id: 1.0}, args
                )
                brain.reset_to_base()
            tier_eval["trained"] = trained_info
            results[tier_label] = tier_eval
        brain.reset_to_base()

    return results


def _attach_evaluation(
    report: dict[str, Any],
    results: dict[str, dict[str, Any]],
    mode: str,
) -> None:
    scored_all = True
    summary: dict[str, Any] = {"mode": mode, "tiers": {}}
    for tier in report["tiers"]:
        label = str(tier["tier_words"])
        ev = results.get(label)
        if ev is None:
            tier["evaluation"] = None
            scored_all = False
            continue
        tier["evaluation"] = ev
        expected_n = len(tier["items"])
        for key in ("base", "lora"):
            if key in ev:
                if ev[key]["metrics"]["n_items"] != expected_n:
                    scored_all = False
        tier_summary: dict[str, Any] = {}
        if "base" in ev:
            tier_summary["base"] = ev["base"]["metrics"]
        if "lora" in ev:
            tier_summary["lora"] = ev["lora"]["metrics"]
        if "base" in ev and "lora" in ev:
            mb = ev["base"]["metrics"]
            ml = ev["lora"]["metrics"]
            tier_summary["lora_minus_base"] = {
                "exact_contains_rate": round(
                    ml["exact_contains_rate"] - mb["exact_contains_rate"], 4
                ),
                "mean_token_f1": round(ml["mean_token_f1"] - mb["mean_token_f1"], 4),
                "mean_token_recall": round(
                    ml["mean_token_recall"] - mb["mean_token_recall"], 4
                ),
            }
        summary["tiers"][label] = tier_summary
    report["evaluation_summary"] = summary
    report["checks"]["all_evaluation_items_scored"] = bool(scored_all)
    report["status"] = "evaluation_completed"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Living Mind per-adapter capacity curve benchmark (10K/50K/200K/800K words)."
    )
    parser.add_argument(
        "--book-path",
        default=str(DEFAULT_BOOK_PATH),
        help="Path to a long local text book (default: data_factory/knowledge/king_james_bible.txt).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate slicing, word counts, disjointness, and report formatting on CPU (0.0 GB GPU).",
    )
    parser.add_argument(
        "--eval-mode",
        choices=("base", "lora", "compare"),
        default="base",
        help="Evaluation mode for GPU runs: base only, per-tier lora, or compare both.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for held-out item selection.")
    parser.add_argument("--items-per-tier", type=int, default=8, help="Held-out items per tier.")
    parser.add_argument(
        "--words-per-item", type=int, default=64, help="Total held-out words per item (context + target)."
    )
    parser.add_argument("--prompt-words", type=int, default=16, help="Context words shown in each item prompt.")
    parser.add_argument(
        "--holdout-words-per-tier",
        type=int,
        default=1024,
        help="Held-out word chunk reserved per tier (must fit after max tier + gap).",
    )
    parser.add_argument(
        "--gap-words", type=int, default=256, help="Guard word gap between max tier train slice and held-out region."
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=64, help="Generation budget per held-out continuation (GPU runs)."
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0, help="Decoding temperature for evaluation (GPU runs)."
    )
    parser.add_argument("--lobe-rank", type=int, default=16, help="LoRA rank for per-tier training (lora/compare).")
    parser.add_argument("--lobe-scale", type=float, default=2.0, help="LoRA scale for per-tier training.")
    parser.add_argument(
        "--lobe-learning-rate",
        type=float,
        default=None,
        help="Optional StudyConfig learning_rate override for per-tier training.",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Optional isolated work dir for vault/lobes during GPU eval (default: fresh temp dir).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="Output directory for JSON/Markdown reports when actually evaluating (default: results/).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.prompt_words < 1 or args.prompt_words >= args.words_per_item:
        raise SystemExit("Error: --prompt-words must be >= 1 and < --words-per-item")
    if args.holdout_words_per_tier < args.items_per_tier * args.words_per_item:
        raise SystemExit(
            "Error: --holdout-words-per-tier must be >= --items-per-tier * --words-per-item"
        )

    book_path = Path(args.book_path).expanduser().resolve()
    if not book_path.is_file():
        raise SystemExit(f"Error: book not found: {book_path}")
    raw_text = book_path.read_text(encoding="utf-8", errors="replace")
    body, gutenberg_stripped = _strip_gutenberg(raw_text)
    book_title = book_path.stem.replace("_", " ").strip() or book_path.name

    try:
        slices, meta = build_tier_slices(
            body,
            DEFAULT_TIERS,
            seed=args.seed,
            items_per_tier=args.items_per_tier,
            words_per_item=args.words_per_item,
            prompt_words=args.prompt_words,
            holdout_words_per_tier=args.holdout_words_per_tier,
            gap_words=args.gap_words,
            book_title=book_title.title(),
        )
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from exc

    checks = verify_slices(slices, DEFAULT_TIERS)
    book_meta = {
        "name": book_path.name,
        "display_path": _display_path(book_path),
        "total_words": meta["total_words"],
        "gutenberg_stripped": bool(gutenberg_stripped),
        "processed_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
    }
    report = build_report(
        dry_run=args.dry_run,
        args=args,
        slices=slices,
        meta=meta,
        book_meta=book_meta,
        checks=checks,
    )

    if args.dry_run:
        if any(m == "mlx" or m.startswith("mlx.") for m in sys.modules):
            raise RuntimeError("Dry-run unexpectedly imported MLX")
        report["checks"]["mlx_not_imported"] = True
        json_text, markdown_text = finalize_report_format(report)
        failed = [k for k, v in report["checks"].items() if not v]
        if failed:
            print(f"DRY-RUN FAILED checks: {failed}", file=sys.stderr)
            return 1
        print("Capacity Curve Dry-Run (CPU only, 0.0 GB GPU)")
        print(f"Book: {book_meta['display_path']} | total words: {meta['total_words']:,} | "
              f"Gutenberg stripped: {gutenberg_stripped}")
        print(f"Seed: {args.seed} | items/tier: {args.items_per_tier} | words/item: {args.words_per_item} "
              f"(context {args.prompt_words} + target {args.words_per_item - args.prompt_words}) | "
              f"holdout/tier: {meta['holdout_words_per_tier_effective']} words | gap: {args.gap_words}")
        print("")
        print("Tier slicing verification:")
        for t in report["tiers"]:
            print(
                f"  tier={t['tier_words']:>7,} | train=[{t['train_word_start']:,},{t['train_word_end']:,}) "
                f"words={t['train_word_count_actual']:,} | holdout=[{t['holdout_word_start']:,},"
                f"{t['holdout_word_end']:,}) words={t['holdout_word_count_actual']:,} | "
                f"items={len(t['items'])} | 12gram_overlap={t['lexical_overlap_12grams_with_train']} | "
                f"skipped_blocks={t['blocks_skipped_lexical_overlap']}"
            )
        print("")
        print("Checks:")
        for name, ok in report["checks"].items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        print("")
        print(
            f"JSON validation: round-trip OK | {len(json_text.encode('utf-8')):,} bytes | "
            f"top-level keys={sorted(report.keys())}"
        )
        print(
            f"Markdown validation: rendered OK | {len(markdown_text.encode('utf-8')):,} bytes | "
            f"preview below"
        )
        print("")
        print("--- Markdown Report Preview ---")
        print(markdown_text)
        print("--- End Preview ---")
        print("")
        print("Dry-run complete: eval_mode was NOT executed; no MLX imports; no output files written.")
        return 0

    if args.eval_mode in ("lora", "compare"):
        print("WARNING: GPU evaluation requested (lora/compare); acquiring OneModelGPULease.", flush=True)
    results = run_evaluation(slices, args, book_title.title())
    _attach_evaluation(report, results, args.eval_mode)
    json_text, markdown_text = finalize_report_format(report)
    failed = [k for k, v in report["checks"].items() if not v]
    if failed:
        print(f"Evaluation finished with FAILED checks: {failed}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"capacity_curve_{args.eval_mode}.json"
    md_path = out_dir / f"capacity_curve_{args.eval_mode}.md"
    json_path.write_text(json_text + "\n", encoding="utf-8")
    md_path.write_text(markdown_text, encoding="utf-8")
    print(json_text)
    print(f"\nWrote {json_path}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
