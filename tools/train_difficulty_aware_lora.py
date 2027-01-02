#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Pure CPU logic (0.0 GB GPU) — imported by unit tests.
# ---------------------------------------------------------------------------

LETTERS = "ABCDEFGHIJ"


def normalize_text_for_dedupe(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", "", text)
    return text.strip()


def ngram_tokens(text: str) -> list[str]:
    return normalize_text_for_dedupe(text).split()


def has_13gram_overlap(candidate: str, reference_texts: list[str], n: int = 13) -> bool:
    """Return True if candidate shares any n-gram with any reference (strict 13-gram dedupe)."""
    ctoks = ngram_tokens(candidate)
    if len(ctoks) < n:
        # For very short texts, fall back to exact normalized equality.
        c_norm = " ".join(ctoks)
        return any(" ".join(ngram_tokens(r)) == c_norm and c_norm != "" for r in reference_texts)
    cgrams = {" ".join(ctoks[i:i+n]) for i in range(len(ctoks) - n + 1)}
    for ref in reference_texts:
        rtoks = ngram_tokens(ref)
        if len(rtoks) < n:
            if " ".join(rtoks) == " ".join(ctoks) and rtoks:
                return True
            continue
        for i in range(len(rtoks) - n + 1):
            g = " ".join(rtoks[i:i+n])
            if g in cgrams:
                return True
    return False


def filter_deduped_questions(
    questions: list[dict[str, Any]],
    heldout_eval_items: list[dict[str, Any]],
    *,
    ngram_n: int = 13,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Strictly 13-gram dedupe training questions against held-out eval questions.

    Returns (kept, dropped).
    """
    refs = [str(it.get("question") or it.get("prompt") or "") for it in heldout_eval_items]
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for q in questions:
        qtext = str(q.get("question") or q.get("prompt") or "")
        if has_13gram_overlap(qtext, refs, n=ngram_n):
            row = dict(q)
            row["dedupe_reason"] = f"{ngram_n}-gram overlap with held-out eval"
            dropped.append(row)
        else:
            kept.append(q)
    return kept, dropped


def solve_rate(correct_count: int, k: int) -> float:
    if k <= 0:
        return 0.0
    return float(correct_count) / float(k)


def bucket_for_p_solve(p_solve: float, k: int = 6) -> str:
    """Bucket by empirical solve rate.

    Easy: p_solve >= 5/6
    Medium/Hard: 1/6 <= p_solve <= 4/6
    Unsolved: 0/6
    """
    if k != 6:
        # Generalize proportionally while preserving the named thresholds.
        easy_thr = 5.0 / 6.0
        hard_low = 1.0 / 6.0
        hard_high = 4.0 / 6.0
    else:
        easy_thr, hard_low, hard_high = 5.0 / 6.0, 1.0 / 6.0, 4.0 / 6.0
    if p_solve >= easy_thr - 1e-12:
        return "easy"
    if p_solve <= 0.0 + 1e-12:
        return "unsolved"
    if hard_low - 1e-12 <= p_solve <= hard_high + 1e-12:
        return "medium_hard"
    # Values between 0 and 1/6 (impossible for k=6 integers) or between 4/6 and 5/6:
    # treat as medium_hard to avoid accidental length pressure.
    if 0.0 < p_solve < easy_thr:
        return "medium_hard"
    return "unsolved"


def _trace_length(trace: dict[str, Any]) -> int:
    # Prefer token count if present; fallback to char length.
    for key in ("n_tokens", "tokens", "completion_tokens"):
        v = trace.get(key)
        if v is not None:
            try:
                return int(v)
            except Exception:
                pass
    txt = str(trace.get("text") or trace.get("completion") or "")
    return len(txt)


def _is_verified_correct(trace: dict[str, Any]) -> bool:
    return bool(trace.get("ok") or trace.get("correct") or trace.get("verified_correct"))


def _trace_text(trace: dict[str, Any]) -> str:
    return str(trace.get("text") or trace.get("completion") or "")


def select_trace_for_bucket(
    rollouts: list[dict[str, Any]],
    bucket: str,
    *,
    reference_trace: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Select the training trace according to the bucket policy.

    - easy: shortest verified correct trace (prunes rambling/double-checking)
    - medium_hard: ZERO length penalty — clearest/median-length verified correct trace
    - unsolved: optionally include textbook-grounded reference trace (if provided), else None
    """
    correct = [r for r in rollouts if _is_verified_correct(r) and _trace_text(r).strip()]
    if bucket == "easy":
        if not correct:
            return None
        # shortest verified correct trace; stable tie-break by lower token/chars then index-ish hash
        return sorted(correct, key=lambda r: (_trace_length(r), len(_trace_text(r))))[0]

    if bucket == "medium_hard":
        if not correct:
            return None
        # median-length verified correct trace (no length penalty / no shortest bias)
        ordered = sorted(correct, key=lambda r: (_trace_length(r), len(_trace_text(r))))
        mid = len(ordered) // 2
        # For even counts, pick the upper-middle (not the shorter of the two middles).
        return ordered[mid]

    if bucket == "unsolved":
        if reference_trace and str(reference_trace).strip():
            return {
                "text": str(reference_trace),
                "ok": True,
                "verified_correct": True,
                "source": "textbook_reference",
                "n_tokens": max(1, len(str(reference_trace)) // 4),
            }
        return None

    raise ValueError(f"Unknown bucket: {bucket!r}")


def build_rollout_record(
    *,
    question: str,
    answer: str,
    subject: str,
    rollouts: list[dict[str, Any]],
    reference_trace: Optional[str] = None,
    k: int = 6,
) -> dict[str, Any]:
    """Build a per-question rollouts record with bucket/selection."""
    correct_count = sum(1 for r in rollouts if _is_verified_correct(r))
    p = solve_rate(correct_count, k)
    bucket = bucket_for_p_solve(p, k=k)
    selected = select_trace_for_bucket(rollouts, bucket, reference_trace=reference_trace)
    return {
        "subject": subject,
        "question": question,
        "answer": answer,
        "k": k,
        "correct_count": correct_count,
        "p_solve": round(p, 6),
        "bucket": bucket,
        "selected_trace": selected,
        "rollouts": rollouts,
        "has_reference_trace": bool(reference_trace and str(reference_trace).strip()),
    }


def build_training_dataset(
    rollout_records: list[dict[str, Any]],
    *,
    mode: str = "sft",  # "sft" or "orpo"
    lambda_nll: float = 0.7,
    easy_length_penalty: float = 0.02,
    hard_length_penalty: float = 0.0,
    unsolved_nll_anchor_weight: float = 2.0,
) -> dict[str, Any]:
    """Build a training dataset from rollout records.

    - SFT: emits chosen-only examples with NLL anchor weight; pack_sequences is always False.
    - ORPO: emits chosen (+optional rejected) with difficulty-weighted penalties:
        * Easy bucket: length penalty applies (easy_length_penalty)
        * Medium/Hard bucket: ZERO length penalty, lambda_nll anchored >= 0.5
        * Unsolved: only reference-trace anchored SFT-style example (no off-policy preference pair)
    """
    mode = str(mode).strip().lower()
    if mode not in {"sft", "orpo"}:
        raise ValueError(f"mode must be 'sft' or 'orpo', got {mode!r}")
    if mode == "orpo" and float(lambda_nll) < 0.5:
        raise ValueError("Difficulty-Weighted ORPO requires lambda_nll >= 0.5 to anchor Hard bucket")

    examples: list[dict[str, Any]] = []
    stats = {"easy": 0, "medium_hard": 0, "unsolved": 0, "skipped": 0}
    for rec in rollout_records:
        bucket = rec["bucket"]
        sel = rec.get("selected_trace")
        if sel is None or not str(sel.get("text") or "").strip():
            stats["skipped"] += 1
            continue
        stats[bucket] = stats.get(bucket, 0) + 1

        ex: dict[str, Any] = {
            "subject": rec.get("subject"),
            "question": rec.get("question"),
            "answer": rec.get("answer"),
            "bucket": bucket,
            "p_solve": rec.get("p_solve"),
            "chosen": str(sel.get("text") or ""),
            "rejected": None,
            "pack_sequences": False,
            "mode": mode,
        }

        if bucket == "easy":
            ex["length_penalty"] = float(easy_length_penalty)
            ex["lambda_nll"] = float(lambda_nll)
            ex["nll_anchor_weight"] = 1.0
        elif bucket == "medium_hard":
            ex["length_penalty"] = float(hard_length_penalty)  # ZERO by default
            ex["lambda_nll"] = float(lambda_nll)  # anchored
            ex["nll_anchor_weight"] = 1.0
        else:  # unsolved
            ex["length_penalty"] = 0.0
            ex["lambda_nll"] = float(lambda_nll)
            ex["nll_anchor_weight"] = float(unsolved_nll_anchor_weight)
            ex["source"] = sel.get("source", "textbook_reference")

        if mode == "orpo":
            # For ORPO, attach a rejected trace when available (prefer an incorrect rollout).
            wrong = [r for r in rec.get("rollouts", []) if not _is_verified_correct(r) and _trace_text(r).strip()]
            if wrong and bucket != "unsolved":
                # pick a wrong trace deterministically: median-length wrong (avoid trivial empty junk)
                wrong_sorted = sorted(wrong, key=lambda r: (_trace_length(r), len(_trace_text(r))))
                ex["rejected"] = _trace_text(wrong_sorted[len(wrong_sorted) // 2])
            else:
                ex["rejected"] = None
        else:
            ex["rejected"] = None

        # Enforce no packing for all modes (explicit field + invariant).
        ex["pack_sequences"] = False
        examples.append(ex)

    return {
        "mode": mode,
        "pack_sequences": False,
        "lambda_nll": float(lambda_nll),
        "easy_length_penalty": float(easy_length_penalty),
        "hard_length_penalty": float(hard_length_penalty),
        "unsolved_nll_anchor_weight": float(unsolved_nll_anchor_weight),
        "num_examples": len(examples),
        "bucket_counts": stats,
        "examples": examples,
    }


def enforce_pack_sequences_false(config: dict[str, Any]) -> dict[str, Any]:
    """Hard-enforce pack_sequences=False (pure NLL-anchored SFT / safe ORPO)."""
    out = dict(config)
    if out.get("pack_sequences") is True:
        raise ValueError("pack_sequences=True is forbidden for difficulty-aware training; use pack_sequences=False")
    out["pack_sequences"] = False
    # also enforce per-example
    exs = out.get("examples")
    if isinstance(exs, list):
        for ex in exs:
            if isinstance(ex, dict):
                if ex.get("pack_sequences") is True:
                    raise ValueError("Example has pack_sequences=True; forbidden")
                ex["pack_sequences"] = False
    return out


def synthetic_rollouts_for_question(
    *,
    question: str,
    answer: str,
    subject: str,
    correct_count: int,
    k: int = 6,
    seed: int = 0,
) -> dict[str, Any]:
    """Create synthetic rollouts with controlled solve count and varied lengths."""
    rng = random.Random(seed)
    rollouts: list[dict[str, Any]] = []
    # Make correct traces with varied lengths so selection policy matters.
    correct_lengths = [120, 80, 220, 60, 160, 100]  # tokens-ish
    wrong_lengths = [40, 30, 55, 25, 45, 35]
    for i in range(k):
        is_correct = i < correct_count
        if is_correct:
            n_tok = correct_lengths[i % len(correct_lengths)] + rng.randint(0, 5)
            text = f"<think>step by step</think> Final Answer: \\boxed{{{answer}}} " + ("x " * max(1, n_tok // 2))
        else:
            n_tok = wrong_lengths[i % len(wrong_lengths)] + rng.randint(0, 5)
            # wrong / sometimes truncated-looking
            if i == k - 1:
                text = "<think>partial reasoning..."  # truncated-looking wrong
            else:
                text = f"<think>wrong path</think> Final Answer: \\boxed{{WRONG_{i}}} " + ("y " * max(1, n_tok // 2))
        rollouts.append({
            "ok": bool(is_correct),
            "verified_correct": bool(is_correct),
            "text": text,
            "n_tokens": int(n_tok),
            "truncation_reason": "max_tokens" if (not is_correct and i == k - 1) else None,
        })
    rng.shuffle(rollouts)
    return build_rollout_record(
        question=question, answer=answer, subject=subject, rollouts=rollouts,
        reference_trace=(f"<think>textbook grounded derivation</think> Final Answer: \\boxed{{{answer}}}" if correct_count == 0 else None),
        k=k,
    )


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """0.0 GB GPU dry-run: validates bucketing, dedup, dataset construction."""
    k = int(args.k)
    if k != 6:
        print(f"[DRY-RUN] note: brief specifies k=6; running with k={k}", flush=True)
    heldout = [
        {"question": "What is the equilibrium constant expression for N2 + 3H2 <-> 2NH3?"},
        {"question": "In economics, what happens to equilibrium price when supply decreases and demand stays constant?"},
    ]
    # Training questions include one that overlaps heldout (dedupe should drop it) and others.
    train_questions = [
        {"subject": "chemistry", "question": "What is the equilibrium constant expression for N2 + 3H2 <-> 2NH3?", "answer": "K = [NH3]^2 / ([N2][H2]^3)"},  # dup
        {"subject": "chemistry", "question": "Calculate the pH of a 0.01 M HCl solution at 25 C.", "answer": "2"},
        {"subject": "chemistry", "question": "Balance the combustion reaction of propane C3H8 with oxygen.", "answer": "C3H8 + 5O2 -> 3CO2 + 4H2O"},
        {"subject": "economics", "question": "If demand is inelastic, what happens to total revenue when price rises?", "answer": "increases"},
        {"subject": "physics", "question": "A 2 kg block accelerates at 3 m/s^2. What net force acts on it?", "answer": "6 N"},
        {"subject": "math", "question": "Solve for x: 2x + 5 = 17.", "answer": "6"},
    ]

    kept, dropped = filter_deduped_questions(train_questions, heldout, ngram_n=13)
    print(f"[DRY-RUN] dedupe: kept={len(kept)} dropped={len(dropped)} (from {len(train_questions)})", flush=True)
    for d in dropped:
        print(f"[DRY-RUN] dropped duplicate: {d['question'][:80]}", flush=True)

    # Build synthetic rollout records covering all buckets.
    # easy: 5/6 correct, medium_hard: 2/6 correct, unsolved: 0/6 correct
    plan = [
        (kept[0], 5),  # easy
        (kept[1], 2),  # medium_hard
        (kept[2], 0),  # unsolved (has reference)
        (kept[3], 6),  # easy (all correct) - still >=5/6
        (kept[4], 1),  # medium_hard boundary
    ]
    records: list[dict[str, Any]] = []
    for i, (q, cc) in enumerate(plan):
        rec = synthetic_rollouts_for_question(
            question=q["question"], answer=q["answer"], subject=q["subject"], correct_count=cc, k=k, seed=100 + i
        )
        records.append(rec)
        sel = rec["selected_trace"]
        sel_len = _trace_length(sel) if sel else None
        print(
            f"[DRY-RUN] bucket={rec['bucket']} p_solve={rec['p_solve']:.3f} correct={rec['correct_count']}/{k} "
            f"selected_len={sel_len} q={q['question'][:60]}",
            flush=True,
        )

    # Validate key policy properties explicitly.
    easy_rec = next(r for r in records if r["p_solve"] >= 5/6)
    easy_correct = [t for t in easy_rec["rollouts"] if _is_verified_correct(t)]
    easy_selected = easy_rec["selected_trace"]
    assert easy_selected is not None
    assert _trace_length(easy_selected) == min(_trace_length(t) for t in easy_correct), "easy must pick shortest verified correct trace"

    mid_rec = next(r for r in records if 1/6 - 1e-9 <= r["p_solve"] <= 4/6 + 1e-9)
    mid_correct = [t for t in mid_rec["rollouts"] if _is_verified_correct(t)]
    mid_selected = mid_rec["selected_trace"]
    assert mid_selected is not None
    mid_lens = sorted(_trace_length(t) for t in mid_correct)
    assert _trace_length(mid_selected) == mid_lens[len(mid_lens)//2], "medium/hard must pick median-length verified correct trace"
    assert _trace_length(mid_selected) != min(mid_lens) or len(set(mid_lens)) == 1, "medium/hard must not be biased to shortest when lengths differ"

    unsolved_rec = next(r for r in records if r["p_solve"] <= 0.0 + 1e-9)
    assert unsolved_rec["bucket"] == "unsolved"
    assert unsolved_rec["selected_trace"] is not None, "unsolved with reference trace should be kept"
    assert unsolved_rec["selected_trace"].get("source") == "textbook_reference"

    ds_sft = build_training_dataset(records, mode="sft")
    ds_sft = enforce_pack_sequences_false(ds_sft)
    assert ds_sft["pack_sequences"] is False
    assert all(ex["pack_sequences"] is False for ex in ds_sft["examples"])

    ds_orpo = build_training_dataset(records, mode="orpo", lambda_nll=0.7)
    ds_orpo = enforce_pack_sequences_false(ds_orpo)
    assert ds_orpo["pack_sequences"] is False
    assert ds_orpo["lambda_nll"] >= 0.5
    # easy gets length penalty, medium/hard does not
    for ex in ds_orpo["examples"]:
        if ex["bucket"] == "easy":
            assert ex["length_penalty"] > 0.0
        if ex["bucket"] == "medium_hard":
            assert ex["length_penalty"] == 0.0
            assert ex["lambda_nll"] >= 0.5
        if ex["bucket"] == "unsolved":
            assert ex["nll_anchor_weight"] >= 1.0

    report = {
        "dry_run": True,
        "k": k,
        "dedupe_kept": len(kept),
        "dedupe_dropped": len(dropped),
        "records": [
            {
                "subject": r["subject"],
                "question": r["question"],
                "bucket": r["bucket"],
                "p_solve": r["p_solve"],
                "correct_count": r["correct_count"],
                "k": r["k"],
                "selected_len": _trace_length(r["selected_trace"]) if r["selected_trace"] else None,
                "selected_source": (r["selected_trace"] or {}).get("source"),
            }
            for r in records
        ],
        "sft_dataset": {k: v for k, v in ds_sft.items() if k != "examples"},
        "orpo_dataset": {k: v for k, v in ds_orpo.items() if k != "examples"},
        "policy_checks": {
            "easy_picks_shortest_verified_correct": True,
            "medium_hard_picks_median_not_shortest": True,
            "unsolved_keeps_reference_trace": True,
            "pack_sequences_false_enforced": True,
            "orpo_lambda_nll_ge_0_5": True,
        },
    }
    print("[DRY-RUN] policy checks passed:", json.dumps(report["policy_checks"], sort_keys=True), flush=True)
    return report


def _load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    obj = json.loads(raw)
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for k in ("items", "questions", "data", "records"):
            if isinstance(obj.get(k), list):
                return list(obj[k])
    raise ValueError(f"Unsupported JSON structure in {path}")


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _grade_rollout(subject: str, item: dict[str, Any], pred_text: str) -> tuple[bool, str]:
    # Local import to keep dry-run free of heavy deps when not needed.
    from living_mind.academic_arena import extract_mcq_letter_with_meta, grade_math_answer_with_meta
    is_math = subject == "math" or ("options" not in item)
    if is_math:
        ok, pred, _ = grade_math_answer_with_meta(pred_text, str(item.get("answer") or ""))
        return ok, pred
    pred, _, _ = extract_mcq_letter_with_meta(pred_text, len(item.get("options") or []))
    ok = (pred == str(item.get("answer") or "").strip().upper())
    return ok, pred


def run_rollouts(args: argparse.Namespace) -> dict[str, Any]:
    """Stage 1: k rollouts per question on frozen base model (GPU)."""
    from living_mind.brain import LivingBrain
    from living_mind.gpu_lease import OneModelGPULease
    from living_mind.academic_arena import ACADEMIC_MCQ_SYS, ACADEMIC_MATH_SYS, format_mcq_prompt

    questions = _load_json_or_jsonl(Path(args.questions))
    out_path = Path(args.out)
    k = int(args.k)
    max_tokens = int(args.max_tokens)
    max_think_tokens = None if args.max_think_tokens in (None, "None", "") else int(args.max_think_tokens)
    temp = float(args.temp)

    brain = LivingBrain(model_id=args.model_id)
    lease = OneModelGPULease()
    records: list[dict[str, Any]] = []
    with lease.acquire("difficulty_rollouts", args.model_id):
        brain.ensure_loaded()
        for qi, item in enumerate(questions, start=1):
            subject = str(item.get("subject") or args.subject or "unknown").lower()
            question = str(item.get("question") or item.get("prompt") or "")
            answer = str(item.get("answer") or "")
            is_math = subject == "math" or ("options" not in item)
            sys_p = ACADEMIC_MATH_SYS if is_math else ACADEMIC_MCQ_SYS
            prompt = question if is_math else format_mcq_prompt(item)
            rollouts: list[dict[str, Any]] = []
            for ri in range(k):
                out = brain.generate_text(
                    messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": prompt}],
                    lobe_weights={},
                    max_tokens=max_tokens,
                    temp=temp,
                    enable_thinking=True,
                    max_think_tokens=max_think_tokens,
                )
                txt = str(out.get("text") or "")
                ok, pred = _grade_rollout(subject, item, txt)
                rollouts.append({
                    "rollout_idx": ri,
                    "ok": bool(ok),
                    "verified_correct": bool(ok),
                    "pred": pred,
                    "text": txt,
                    "n_tokens": int(out.get("tokens") or 0),
                    "elapsed_s": float(out.get("elapsed_s") or 0.0),
                    "truncation_reason": out.get("truncation_reason"),
                    "think_chopped": bool(out.get("think_chopped")),
                    "hit_max_tokens": bool(out.get("hit_max_tokens")),
                })
                print(
                    f"[ROLLOUT] q={qi}/{len(questions)} r={ri+1}/{k} ok={ok} trunc={out.get('truncation_reason')} toks={out.get('tokens')}",
                    flush=True,
                )
                if out.get("truncation_reason") or out.get("hit_max_tokens") or out.get("think_chopped"):
                    print(
                        f"[LM-TRUNC] q={qi}/{len(questions)} r={ri+1}/{k} reason={out.get('truncation_reason')} hit_max_tokens={out.get('hit_max_tokens')} think_chopped={out.get('think_chopped')}",
                        flush=True,
                    )
            rec = build_rollout_record(
                question=question, answer=answer, subject=subject,
                rollouts=rollouts, reference_trace=item.get("reference_trace"), k=k,
            )
            records.append(rec)
            _save_json(out_path, {"meta": {"stage": "rollouts", "model_id": args.model_id, "k": k, "max_tokens": max_tokens, "max_think_tokens": max_think_tokens, "temp": temp}, "records": records})
            print(f"[ROLLOUT] saved {qi}/{len(questions)} -> {out_path}", flush=True)
    return {"stage": "rollouts", "n": len(records), "out": str(out_path)}


def run_build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    """Stage 2a: build difficulty-aware dataset from rollouts JSON."""
    rollouts_obj = json.loads(Path(args.rollouts).read_text(encoding="utf-8"))
    records = rollouts_obj["records"] if isinstance(rollouts_obj, dict) and "records" in rollouts_obj else rollouts_obj
    heldout_items: list[dict[str, Any]] = []
    if args.heldout_eval:
        heldout_items = _load_json_or_jsonl(Path(args.heldout_eval))
    # Dedupe by question text against heldout.
    questions = [{"question": r.get("question", ""), "subject": r.get("subject", ""), "answer": r.get("answer", "")} for r in records]
    kept_qs, dropped_qs = filter_deduped_questions(questions, heldout_items, ngram_n=13)
    kept_set = {normalize_text_for_dedupe(q["question"]) for q in kept_qs}
    kept_records = [r for r in records if normalize_text_for_dedupe(str(r.get("question") or "")) in kept_set]
    dropped = [r for r in records if normalize_text_for_dedupe(str(r.get("question") or "")) not in kept_set]

    ds = build_training_dataset(
        kept_records,
        mode=args.mode,
        lambda_nll=float(args.lambda_nll),
        easy_length_penalty=float(args.easy_length_penalty),
        hard_length_penalty=float(args.hard_length_penalty),
        unsolved_nll_anchor_weight=float(args.unsolved_nll_anchor_weight),
    )
    ds = enforce_pack_sequences_false(ds)
    ds["meta"] = {
        "stage": "build-dataset",
        "rollouts": str(args.rollouts),
        "heldout_eval": str(args.heldout_eval) if args.heldout_eval else None,
        "dedupe_kept": len(kept_records),
        "dedupe_dropped": len(dropped),
        "ngram_n": 13,
    }
    out = Path(args.out)
    _save_json(out, ds)
    print(f"[DATASET] wrote {out} examples={ds['num_examples']} buckets={ds['bucket_counts']} pack_sequences={ds['pack_sequences']}", flush=True)
    if dropped:
        print(f"[DATASET] dropped {len(dropped)} records due to 13-gram overlap with heldout eval", flush=True)
    return {"stage": "build-dataset", "out": str(out), "num_examples": ds["num_examples"]}


def _lora_keys_for_model(model: Any, *, freeze_moe_router: bool = True) -> list[str]:
    """Return safe LoRA target keys. Router/gating weights are NEVER adapted."""
    from living_mind.study_engine import _detect_is_moe
    is_moe = _detect_is_moe(model)
    if is_moe:
        # Always exclude mlp.gate / router. shared_expert + attention only.
        keys = [
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
        ]
    else:
        keys = [
            "mlp.gate_proj",  # dense MLP gate_proj (not MoE router) is safe
            "mlp.up_proj",
            "mlp.down_proj",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
        ]
    # Extra safety: if caller asked to freeze router (default), strip any router-like keys.
    if freeze_moe_router:
        banned = ("router", "switch_mlp.gate", "mlp.gate.", "linear_attn.in_proj_a", "linear_attn.in_proj_b")
        keys = [k for k in keys if not any(b in k for b in banned)]
    return keys


def apply_nll_anchor_weight(loss: float, grads: Any, weight: float) -> tuple[float, Any]:
    """Scale loss and gradient tree by per-example nll_anchor_weight.

    Used to upweight unsolved/textbook-anchor examples (NLL anchor) without
    changing the optimizer or data packing.
    """
    w = float(weight)
    if w == 1.0:
        return float(loss), grads
    try:
        from mlx.utils import tree_map as _tree_map  # type: ignore
    except Exception:
        # CPU/test fallback: support simple dict/list/tuple/scalar trees.
        def _tree_map(fn, tree):
            if isinstance(tree, dict):
                return {k: _tree_map(fn, v) for k, v in tree.items()}
            if isinstance(tree, list):
                return [_tree_map(fn, v) for v in tree]
            if isinstance(tree, tuple):
                return tuple(_tree_map(fn, v) for v in tree)
            return fn(tree)
    return float(loss) * w, _tree_map(lambda x: x * w, grads)


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    """Stage 2b: train difficulty-aware LoRA (GPU)."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import save_config

    from living_mind.brain import LivingBrain, enable_training_grad_checkpoint, strip_adapter_layers
    from living_mind.gpu_lease import OneModelGPULease
    from living_mind.cartridge_codec import save_cartridge_int8
    from living_mind.shadow_forge import _split_pass_orpo_step, _tokenize_keep_prompt
    from living_mind.study_engine import _detect_is_moe

    ds = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    ds = enforce_pack_sequences_false(ds)
    examples = list(ds.get("examples") or [])
    if not examples:
        raise ValueError("Dataset has no examples")

    mode = str(ds.get("mode") or args.mode).lower()
    pack_sequences = bool(ds.get("pack_sequences", False))
    if pack_sequences:
        raise ValueError("pack_sequences=True is forbidden")

    lobe_id = args.lobe_id
    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else (REPO_ROOT / "data" / "lobes" / lobe_id / "adapters")
    adapter_dir.mkdir(parents=True, exist_ok=True)

    brain = LivingBrain(model_id=args.model_id)
    lease = OneModelGPULease()
    losses: list[float] = []
    with lease.acquire(f"train_{lobe_id}", args.model_id):
        with brain._lock:
            model, tokenizer = brain.ensure_loaded()
            strip_adapter_layers(model)
            is_moe = _detect_is_moe(model)
            keys = _lora_keys_for_model(model, freeze_moe_router=bool(args.freeze_moe_router))
            lora_params = {"rank": int(args.rank), "scale": float(args.scale), "dropout": float(args.dropout), "keys": keys}
            num_layers = int(args.num_layers)
            model.freeze()
            linear_to_lora_layers(model, num_layers, lora_params, use_dora=False)
            enable_training_grad_checkpoint(model)
            save_config(
                {
                    "fine_tune_type": "lora",
                    "num_layers": num_layers,
                    "lora_parameters": lora_params,
                    "model": args.model_id,
                    "lobe_id": lobe_id,
                    "is_moe": is_moe,
                    "training_method": f"difficulty_aware_{mode}",
                    "pack_sequences": False,
                    "freeze_moe_router": bool(args.freeze_moe_router),
                },
                adapter_dir / "adapter_config.json",
            )

            # Build tokenized examples (NO packing).
            tokenized: list[dict[str, Any]] = []
            for ex in examples:
                q = str(ex.get("question") or "")
                a = str(ex.get("chosen") or "")
                subj = str(ex.get("subject") or "general")
                sys_prompt = f"You are an expert {subj} tutor. Solve carefully and end with `Final Answer: \\boxed{{...}}`."
                c_ids, c_off = _tokenize_keep_prompt(tokenizer, sys_prompt, q, a, int(args.max_seq_length))
                r_ids_arr, r_off = None, 0
                rej = ex.get("rejected")
                if mode == "orpo" and rej:
                    r_ids, r_off = _tokenize_keep_prompt(tokenizer, sys_prompt, q, str(rej), int(args.max_seq_length))
                    r_ids_arr = mx.array([r_ids], dtype=mx.int32)
                tokenized.append({
                    "chosen_ids": mx.array([c_ids], dtype=mx.int32),
                    "chosen_off": c_off,
                    "rejected_ids": r_ids_arr,
                    "rejected_off": r_off,
                    "bucket": ex.get("bucket"),
                    "lambda_nll": float(ex.get("lambda_nll", args.lambda_nll)),
                    "length_penalty": float(ex.get("length_penalty", 0.0)),
                    "nll_anchor_weight": float(ex.get("nll_anchor_weight", 1.0)),
                })

            iters = int(args.iters)
            warmup = optim.schedulers.linear_schedule(float(args.lr) * 0.1, float(args.lr), min(10, max(2, iters // 10)))
            cosine = optim.schedulers.cosine_decay(float(args.lr), max(1, iters - min(10, max(2, iters // 10))), float(args.lr) * 0.1)
            boundary = min(10, max(2, iters // 10))
            optimizer = optim.AdamW(learning_rate=optim.schedulers.join_schedules([warmup, cosine], [boundary]), weight_decay=0.01)

            model.train()
            t_rep = time.perf_counter()
            toks = 0
            for step in range(1, iters + 1):
                ex = tokenized[(step - 1) % len(tokenized)]
                nll_anchor_weight = float(ex.get("nll_anchor_weight", 1.0))
                if mode == "orpo":
                    # Difficulty-weighted ORPO: easy gets length penalty and hard anchored by lambda_nll.
                    lam = float(ex.get("lambda_nll", args.lambda_nll))
                    ex_for_loss = dict(ex)
                    if ex.get("bucket") == "easy" and float(ex.get("length_penalty", 0.0)) > 0.0:
                        # Encourage shorter traces by slightly increasing ORPO pressure on easy bucket only.
                        lam = max(0.5, lam + float(ex.get("length_penalty", 0.0)))
                    # lambda_nll is the ORPO/NLL anchor term weight passed to the split ORPO step.
                    lambda_or = float(min(1.0, max(0.0, lam)))
                    lv, g = _split_pass_orpo_step(model, ex_for_loss, lambda_or=lambda_or, label_smoothing=0.0, num_trainable_layers=num_layers)
                else:
                    # Pure NLL-anchored SFT (pack_sequences=False). Use _split_pass_orpo_step SFT path (rejected None).
                    sft_ex = {"chosen_ids": ex["chosen_ids"], "chosen_off": ex["chosen_off"], "rejected_ids": None, "rejected_off": 0}
                    lv, g = _split_pass_orpo_step(model, sft_ex, lambda_or=0.0, label_smoothing=0.0, num_trainable_layers=num_layers)
                # Apply per-example NLL anchor weight (e.g. unsolved textbook-anchor rows).
                lv, g = apply_nll_anchor_weight(float(lv), g, nll_anchor_weight)
                g, _ = optim.clip_grad_norm(g, max_norm=1.0)
                optimizer.update(model, g)
                mx.eval(model.trainable_parameters(), optimizer.state)
                mx.clear_cache()
                losses.append(float(lv))
                toks += int(ex["chosen_ids"].shape[1])
                if step % 10 == 0 or step == iters:
                    dt = max(time.perf_counter() - t_rep, 1e-4)
                    print(f"[TRAIN] step {step}/{iters} loss={sum(losses[-10:])/min(10,len(losses)):.4f} tok/s={toks/dt:.1f}", flush=True)
                    t_rep = time.perf_counter(); toks = 0

            mx.save_safetensors(str(adapter_dir / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
            model.eval()
            strip_adapter_layers(model)
            mx.clear_cache()

    pack_info = None
    if bool(getattr(args, "pack_int8", True)):
        # INT8 packing via cartridge_codec.py
        from living_mind.cartridge_codec import save_cartridge_int8
        tensors = mx.load(str(adapter_dir / "adapters.safetensors"))
        pack_info = save_cartridge_int8(dict(tensors), adapter_dir, keep_fp16=False)
        print(f"[TRAIN] packed INT8: {pack_info}", flush=True)
    else:
        print("[TRAIN] pack-int8 disabled; kept FP16 adapters.safetensors", flush=True)

    report = {
        "stage": "train",
        "lobe_id": lobe_id,
        "mode": mode,
        "pack_sequences": False,
        "freeze_moe_router": bool(args.freeze_moe_router),
        "num_examples": len(examples),
        "iters": int(args.iters),
        "start_loss": round(losses[0], 6) if losses else None,
        "end_loss": round(losses[-1], 6) if losses else None,
        "adapter_dir": str(adapter_dir),
        "pack_info": pack_info,
        "pack_int8": bool(getattr(args, "pack_int8", True)),
    }
    _save_json(adapter_dir / "difficulty_training_report.json", report)
    return report


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Difficulty-aware k=6 on-policy distillation / mastery trainer (W403).")
    ap.add_argument("--stage", choices=["rollouts", "build-dataset", "train", "dry-run"], default="dry-run")
    ap.add_argument("--dry-run", action="store_true", help="Run synthetic bucketing/dedupe/dataset construction with 0.0 GB GPU")
    # Common
    ap.add_argument("--model-id", default="mlx-community/Qwen3.5-35B-A3B-4bit")
    ap.add_argument("--subject", default="chemistry")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--out", default="results/w403_difficulty_dry_run.json")
    # Rollouts
    ap.add_argument("--questions", help="JSON/JSONL questions file for rollouts")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-think-tokens", default="None")
    ap.add_argument("--temp", type=float, default=0.6)
    # Build dataset
    ap.add_argument("--rollouts", help="Rollouts JSON from stage rollouts")
    ap.add_argument("--heldout-eval", help="Held-out eval JSON/JSONL for strict 13-gram dedupe")
    ap.add_argument("--mode", choices=["sft", "orpo"], default="sft")
    ap.add_argument("--lambda-nll", type=float, default=0.7)
    ap.add_argument("--easy-length-penalty", type=float, default=0.02)
    ap.add_argument("--hard-length-penalty", type=float, default=0.0)
    ap.add_argument("--unsolved-nll-anchor-weight", type=float, default=2.0)
    # Train
    ap.add_argument("--dataset", help="Dataset JSON from build-dataset stage")
    ap.add_argument("--lobe-id", default="difficulty_mastery_lobe")
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--iters", type=int, default=90)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-seq-length", type=int, default=1400)
    ap.add_argument("--freeze-moe-router", action="store_true", default=True, help="Only adapt attention+MLP projections; never MoE gating router weights (default: true)")
    ap.add_argument("--no-freeze-moe-router", dest="freeze_moe_router", action="store_false")
    ap.add_argument("--pack-int8", action="store_true", default=True, help="Pack adapters to INT8 via cartridge_codec (default: true)")
    ap.add_argument("--no-pack-int8", dest="pack_int8", action="store_false", help="Disable INT8 packing")
    args = ap.parse_args(argv)

    if args.dry_run or args.stage == "dry-run":
        report = run_dry_run(args)
        out = REPO_ROOT / args.out
        _save_json(out, report)
        print(f"[W403] dry-run report written: {out}", flush=True)
        return 0

    if args.stage == "rollouts":
        if not args.questions:
            raise SystemExit("--questions is required for --stage rollouts")
        report = run_rollouts(args)
    elif args.stage == "build-dataset":
        if not args.rollouts:
            raise SystemExit("--rollouts is required for --stage build-dataset")
        report = run_build_dataset(args)
    elif args.stage == "train":
        if not args.dataset:
            raise SystemExit("--dataset is required for --stage train")
        report = run_train(args)
    else:
        raise SystemExit(f"Unknown stage: {args.stage}")

    out = REPO_ROOT / args.out
    _save_json(out, report)
    print(f"[W403] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
