#!/usr/bin/env python3
"""
Living Mind — Publishable 13-Gram & Normalized-Question Train/Test Overlap Audit (CPU only, 0.0 GB GPU)

Compares locally present training corpora in `data_factory/` (STRICTLY excluding
`data_factory/frontier_logs/` by resolved path) and `sample_books/` against held-out
benchmark / evaluation questions declared or referenced by `benchmarks/` and `experiments/`.

What this script computes:
  1. Exact 13-gram overlap: a benchmark question overlaps a training source if ANY exact
     13-token sequence of its normalized question appears contiguously in the normalized
     training source text.
  2. Normalized-question overlap: the full normalized benchmark question either:
       (a) exactly equals a normalized `question`/`prompt`/`q`/`problem` field of a
           structured training record, or
       (b) appears as a contiguous normalized token subsequence inside a training string
           (only for questions with >= 4 normalized tokens, so trivial one-word queries
           such as "hi" cannot collide on a single token).

Normalization matches the repository's existing academic dedup helpers
(`experiments/fetch_academic_datasets.py`, `living_mind/factory_trainer.py`):
lowercase + `re.findall(r"[a-z0-9]+", text.lower())`.

The audit is strictly read-only with respect to all training/eval data and writes only
`results/overlap_audit.json` and `results/OVERLAP_AUDIT.md` (unless `--dry-run` is given).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

NGRAM_N = 13
MIN_SUBSTRING_QUESTION_TOKENS = 4
QUESTION_FIELD_KEYS = ("question", "prompt", "q", "problem")
TEXT_EXTENSIONS = {".txt", ".md", ".jsonl", ".json", ".tsv", ".py", ".gdshader", ".csv", ".yaml", ".yml", ".toml"}
BINARY_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".glb", ".fbx", ".blend", ".parquet", ".zip", ".bin", ".npy", ".npz", ".safetensors"}

# Explicit data_factory paths that are held-out evaluation data / metadata, not training corpora.
HELD_OUT_EVAL_PREFIXES = ("data_factory/academic/eval/",)
HELD_OUT_EVAL_FILES = {
    "data_factory/chess/puzzles_eval_24.json",
    "data_factory/chess/puzzles_eval_heldout.json",
    "data_factory/knowledge/codex_of_valdris_exam.json",
}
NON_TRAINING_METADATA_FILES = {
    "data_factory/README.md": "documentation, not training corpus",
    "data_factory/academic/manifest.json": "dataset manifest metadata, not training corpus",
    "data_factory/gaming_aaa/deepseek_props/manifest.json": "dataset manifest metadata, not training corpus",
    "data_factory/gaming_aaa/qwen4_after_verified/summary.json": "evaluation summary metadata, not training corpus",
}

# Kept deliberately narrow: only benchmark/eval prompt structures we verified in this repo.
TUPLE_PROMPT_RULES: dict[tuple[str, str], int] = {
    ("experiments/study_entire_bible_qwen4.py", "FUN_FACT_PROMPTS"): 1,
    ("experiments/eval_qwen4_gaming_aaa.py", "tests"): 2,
    ("experiments/train_qwen4_gaming_aaa.py", "tests"): 2,
    ("experiments/run_academic_college_mastery.py", "route_tests"): 0,
    ("experiments/run_academic_college_mastery.py", "forget_tests"): 1,
}
LIST_STRING_RULES: set[tuple[str, str]] = {
    ("benchmarks/bench_router_500.py", "casual_ood"),
}
SKIP_BENCHMARK_PYTHON_FILES = {
    "benchmarks/audit_train_test_overlap.py",  # this audit script itself
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def norm_text(text: str) -> str:
    return " ".join(tokenize(text))


def ngrams_13(tokens: list[str]) -> set[tuple[str, ...]]:
    if len(tokens) < NGRAM_N:
        return set()
    return {tuple(tokens[i : i + NGRAM_N]) for i in range(len(tokens) - NGRAM_N + 1)}


def iter_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from iter_strings(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from iter_strings(value)


def iter_question_fields(obj: Any, key_hint: str | None = None) -> Iterable[tuple[str, str]]:
    """Yield (field_name, text) for string values under question-like JSON keys."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, str) and str(key).lower() in QUESTION_FIELD_KEYS:
                yield (str(key).lower(), value)
            else:
                yield from iter_question_fields(value, key_hint)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from iter_question_fields(value, key_hint)


# ---------------------------------------------------------------------------
# Safe AST evaluation for benchmark question extraction (never imports/execs repo code)
# ---------------------------------------------------------------------------
MISSING = object()


def eval_ast(node: ast.AST | None, env: dict[str, Any]) -> Any:
    if node is None:
        return MISSING
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for piece in node.values:
            if isinstance(piece, ast.Constant):
                parts.append(str(piece.value))
            elif isinstance(piece, ast.FormattedValue):
                # Deterministic placeholder for dynamic f-string expressions; both train/eval
                # prompts with the same expression (e.g. AFTER_EXPORTS) normalize identically.
                parts.append(" " + ast.unparse(piece.value) + " ")
            else:
                return MISSING
        return "".join(parts)
    if isinstance(node, ast.Name):
        return env.get(node.id, MISSING)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = eval_ast(node.left, env)
        right = eval_ast(node.right, env)
        if left is MISSING or right is MISSING:
            return MISSING
        if isinstance(left, str) and isinstance(right, str):
            return left + right
        if isinstance(left, list) and isinstance(right, list):
            return left + right
        if isinstance(left, tuple) and isinstance(right, tuple):
            return left + right
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return left + right
        return MISSING
    if isinstance(node, ast.List):
        out = []
        for elt in node.elts:
            value = eval_ast(elt, env)
            if value is MISSING:
                return MISSING
            out.append(value)
        return out
    if isinstance(node, ast.Tuple):
        out_items = []
        for elt in node.elts:
            value = eval_ast(elt, env)
            if value is MISSING:
                return MISSING
            out_items.append(value)
        return tuple(out_items)
    if isinstance(node, ast.Dict):
        out_dict = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                return MISSING
            key_val = eval_ast(k, env)
            val_val = eval_ast(v, env)
            if key_val is MISSING or val_val is MISSING:
                return MISSING
            out_dict[key_val] = val_val
        return out_dict
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        val = eval_ast(node.operand, env)
        if isinstance(val, (int, float)):
            return -val
    if isinstance(node, ast.Subscript):
        obj = eval_ast(node.value, env)
        sl = eval_ast(node.slice, env)
        if obj is not MISSING and sl is not MISSING:
            try:
                return obj[sl]
            except Exception:
                return MISSING
    return MISSING


def _dict_string(node: ast.Dict, key: str, env: dict[str, Any]) -> str | None:
    for k_node, v_node in zip(node.keys, node.values):
        if isinstance(k_node, ast.Constant) and k_node.value == key:
            val = eval_ast(v_node, env)
            if isinstance(val, str):
                return val
    return None


def _dict_field(node: ast.Dict, env: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        val = _dict_string(node, key, env)
        if val is not None and val.strip():
            return val
    return None


def _extract_agentic_tasks(node: ast.List, env: dict[str, Any]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for elt in node.elts:
        if not isinstance(elt, ast.Dict):
            continue
        task_id = _dict_string(elt, "id", env)
        lang = _dict_string(elt, "lang", env)
        category = _dict_string(elt, "category", env)
        error_hint = _dict_string(elt, "error_hint", env)
        files_node = None
        for k_node, v_node in zip(elt.keys, elt.values):
            if isinstance(k_node, ast.Constant) and k_node.value == "files":
                files_node = v_node
                break
        files = eval_ast(files_node, env) if files_node is not None else MISSING
        if not (isinstance(files, dict) and lang and category and error_hint is not None):
            continue
        parts = [f"Debugging Task ({lang} / {category}):"]
        for fname, content in files.items():
            parts.append(f"### File: `{fname}`\n```{lang}\n{content}```")
        parts.append(f"### Observed Test / Build Output\n```\n{error_hint}\n```")
        parts.append("Fix the bug surgically (or reply `NO_CHANGES_NEEDED` if all tests already pass and no bug exists).")
        out.append((str(task_id or len(out)), "\n\n".join(parts)))
    return out


def extract_static_benchmark_questions(
    rel_path: str, root: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    """Parse one benchmarks/ or experiments/ Python file via AST and return question records."""
    if rel_path in SKIP_BENCHMARK_PYTHON_FILES:
        return [], [], None
    fp = root / rel_path
    try:
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
    except Exception as exc:  # syntax errors in a concurrently edited file are reported, not fatal
        return [], [], f"ast_parse_error: {type(exc).__name__}: {exc}"

    env: dict[str, Any] = {}
    for stmt in tree.body:
        targets: list[ast.expr] = []
        value_node: ast.AST | None = None
        if isinstance(stmt, ast.Assign):
            targets, value_node = list(stmt.targets), stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            targets, value_node = [stmt.target], stmt.value
        if value_node is None:
            continue
        val = eval_ast(value_node, env)
        for target in targets:
            if isinstance(target, ast.Name) and val is not MISSING:
                env[target.id] = val

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    group_methods: dict[str, str] = {}

    def add(group: str, text: str, item_id: Any, method: str) -> None:
        if not isinstance(text, str) or not text.strip():
            return
        groups[group].append(
            {
                "question": text,
                "item_id": None if item_id is None else str(item_id),
                "group": group,
                "extraction": method,
            }
        )
        group_methods.setdefault(group, method)

    # Special structural case: bench_agentic_engineering.TASKS has no "prompt" field; the
    # benchmark prompt is built by build_task_prompt(task). Reconstruct the identical text.
    if rel_path == "benchmarks/bench_agentic_engineering.py":
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            value_node: ast.AST | None = None
            if isinstance(node, ast.Assign):
                targets, value_node = list(node.targets), node.value
            elif isinstance(node, ast.AnnAssign):
                targets, value_node = [node.target], node.value
            if (
                value_node is not None
                and isinstance(value_node, ast.List)
                and any(isinstance(t, ast.Name) and t.id == "TASKS" for t in targets)
            ):
                for task_id, prompt in _extract_agentic_tasks(value_node, env):
                    add("TASKS", prompt, task_id, "ast_reconstructed_build_task_prompt")
        # Also continue scanning for any other literal benchmark question lists.

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = list(node.targets) if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if not isinstance(target, ast.Name) or node.value is None:
                    continue
                var = target.id
                value_node = node.value

                # 1) Uppercase *_PROMPT string constants (e.g. UNSEEN_CABIN_PROMPT), excluding SYS prompts.
                if (
                    isinstance(value_node, ast.Constant)
                    and isinstance(value_node.value, str)
                    and var.isupper()
                    and "PROMPT" in var
                    and "SYS" not in var
                    and "SYSTEM" not in var
                ):
                    add(var, value_node.value, None, "ast_prompt_string_constant")
                    continue
                if isinstance(value_node, ast.JoinedStr) and var.isupper() and "PROMPT" in var and "SYS" not in var:
                    val = eval_ast(value_node, env)
                    if isinstance(val, str):
                        add(var, val, None, "ast_prompt_fstring_constant")
                    continue

                # 2) Lists / tuples of dicts carrying question-like fields.
                if isinstance(value_node, (ast.List, ast.Tuple)) and value_node.elts:
                    dict_elts = [e for e in value_node.elts if isinstance(e, ast.Dict)]
                    if dict_elts and len(dict_elts) == len(value_node.elts):
                        for elt in dict_elts:
                            q_text = _dict_field(elt, env, QUESTION_FIELD_KEYS)
                            if q_text is not None:
                                item_id = _dict_string(elt, "id", env)
                                add(var, q_text, item_id, "ast_list_of_dicts_question_field")
                        continue

                    # 3) Explicit tuple-index prompt rules verified in the repo.
                    rule_key = (rel_path, var)
                    if rule_key in TUPLE_PROMPT_RULES:
                        idx = TUPLE_PROMPT_RULES[rule_key]
                        for idx_item, elt in enumerate(value_node.elts):
                            if isinstance(elt, (ast.Tuple, ast.List)) and len(elt.elts) > idx:
                                q_val = eval_ast(elt.elts[idx], env)
                                item_id_val = eval_ast(elt.elts[0], env) if elt.elts else None
                                if isinstance(q_val, str):
                                    add(
                                        var,
                                        q_val,
                                        item_id_val if isinstance(item_id_val, (str, int)) else idx_item,
                                        "ast_tuple_prompt_index_rule",
                                    )
                        continue

                    # 4) Explicit plain string-list prompt rules.
                    if rule_key in LIST_STRING_RULES:
                        for idx_item, elt in enumerate(value_node.elts):
                            q_val = eval_ast(elt, env)
                            if isinstance(q_val, str):
                                add(var, q_val, idx_item, "ast_string_list_rule")

    # 5) Critical-thinking neuro-symbolic inline loop:
    #    `for q, expected in [("...", "77"), ...]:`
    if rel_path == "experiments/train_qwen4_critical_thinking.py":
        for node in ast.walk(tree):
            if isinstance(node, ast.For) and isinstance(node.iter, ast.List):
                names = [t.id for t in node.target.elts if isinstance(t, ast.Name)] if isinstance(node.target, (ast.Tuple, ast.List)) else []
                if names and names[0] in {"q", "question"}:
                    for idx_item, elt in enumerate(node.iter.elts):
                        if isinstance(elt, (ast.Tuple, ast.List)) and elt.elts:
                            q_val = eval_ast(elt.elts[0], env)
                            if isinstance(q_val, str):
                                add("neuro_symbolic_benchmark", q_val, idx_item, "ast_for_loop_literal_tuple")

    records: list[dict[str, Any]] = []
    group_meta: list[dict[str, Any]] = []
    for group, items in groups.items():
        group_meta.append(
            {
                "group": group,
                "count": len(items),
                "extraction": group_methods.get(group, "unknown"),
            }
        )
        for item in items:
            rec = dict(item)
            rec["benchmark"] = rel_path
            rec["source_kind"] = "static_benchmark_script"
            rec["file"] = rel_path
            records.append(rec)
    return records, group_meta, None


# ---------------------------------------------------------------------------
# Local held-out eval JSON files referenced by benchmarks/experiments
# ---------------------------------------------------------------------------
def extract_local_eval_json_questions(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    benchmark_sources: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    academic_files = sorted((root / "data_factory" / "academic" / "eval").glob("*.json"))
    for fp in academic_files:
        rel = fp.relative_to(root).as_posix()
        try:
            items = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append({"file": rel, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if not isinstance(items, list):
            errors.append({"file": rel, "error": "expected JSON list"})
            continue
        groups_here: list[dict[str, Any]] = []
        dataset_names = sorted({str(it.get("source", "")) for it in items if isinstance(it, dict) and it.get("source")})
        for idx, it in enumerate(items):
            if not isinstance(it, dict):
                continue
            q = it.get("question")
            if isinstance(q, str) and q.strip():
                rec = {
                    "question": q,
                    "item_id": str(it.get("id", idx)),
                    "group": "eval_json",
                    "extraction": "local_eval_json_question_field",
                    "benchmark": rel,
                    "source_kind": "local_held_out_eval_json",
                    "file": rel,
                }
                records.append(rec)
        groups_here.append({"group": "eval_json", "count": sum(1 for r in records if r["benchmark"] == rel), "extraction": "local_eval_json_question_field"})
        benchmark_sources.append(
            {
                "benchmark": rel,
                "referenced_by": ["experiments/run_academic_college_mastery.py"],
                "local_or_external": "local (snapshotted from external HF eval; present in repo)",
                "source_dataset_names": dataset_names,
                "groups": groups_here,
                "note": "experiments/run_academic_college_mastery.py slices [:40] of each 50-question file (160 used there); full 50-question local files audited here.",
            }
        )

    # Codex of Valdris closed-book exam (explicitly a held-out eval file, referenced by run_massive_book_mastery.py)
    valdris_rel = "data_factory/knowledge/codex_of_valdris_exam.json"
    valdris_fp = root / valdris_rel
    if valdris_fp.exists():
        try:
            data = json.loads(valdris_fp.read_text(encoding="utf-8"))
            groups_here = []
            for section in ("single_volume_questions", "multihop_questions", "temporal_update_questions"):
                items = data.get(section, []) if isinstance(data, dict) else []
                if not isinstance(items, list):
                    continue
                for idx, it in enumerate(items):
                    if isinstance(it, dict) and isinstance(it.get("question"), str) and it["question"].strip():
                        records.append(
                            {
                                "question": it["question"],
                                "item_id": str(it.get("id", idx)),
                                "group": section,
                                "extraction": "local_eval_json_question_field",
                                "benchmark": valdris_rel,
                                "source_kind": "local_held_out_eval_json",
                                "file": valdris_rel,
                            }
                        )
                groups_here.append({"group": section, "count": sum(1 for r in records if r["benchmark"] == valdris_rel and r["group"] == section), "extraction": "local_eval_json_question_field"})
            benchmark_sources.append(
                {
                    "benchmark": valdris_rel,
                    "referenced_by": ["experiments/run_massive_book_mastery.py"],
                    "local_or_external": "local (hand-authored held-out exam stored under data_factory/knowledge; excluded from training scan)",
                    "source_dataset_names": [],
                    "groups": groups_here,
                    "note": "Explicitly an exam (not training); excluded from training corpora.",
                }
            )
        except Exception as exc:
            errors.append({"file": valdris_rel, "error": f"{type(exc).__name__}: {exc}"})

    # Chess held-out puzzles (question representation = FEN position string)
    for rel, note in (
        ("data_factory/chess/puzzles_eval_heldout.json", "60 held-out chess puzzles used by run_qwen4_stage0_diagnostics.py and related eval scripts."),
        ("data_factory/chess/puzzles_eval_24.json", "24-puzzle stratified subset created from puzzles_eval_heldout.json (also used by train_qwen4_critical_thinking.py)."),
    ):
        fp = root / rel
        if not fp.exists():
            continue
        try:
            items = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append({"file": rel, "error": f"{type(exc).__name__}: {exc}"})
            continue
        for idx, it in enumerate(items if isinstance(items, list) else []):
            if not isinstance(it, dict):
                continue
            fen = it.get("fen")
            if isinstance(fen, str) and fen.strip():
                records.append(
                    {
                        "question": fen,
                        "item_id": str(it.get("id", idx)),
                        "group": "chess_puzzle_fen",
                        "extraction": "local_eval_json_fen_field",
                        "benchmark": rel,
                        "source_kind": "local_held_out_eval_json",
                        "file": rel,
                    }
                )
        benchmark_sources.append(
            {
                "benchmark": rel,
                "referenced_by": ["experiments/run_qwen4_stage0_diagnostics.py", "experiments/train_qwen4_critical_thinking.py"],
                "local_or_external": "local (held-out chess puzzle split)",
                "source_dataset_names": ["Lichess puzzles (per repo docs)"],
                "groups": [{"group": "chess_puzzle_fen", "count": sum(1 for r in records if r["benchmark"] == rel), "extraction": "local_eval_json_fen_field"}],
                "note": note + " Question text audited = FEN; 13-gram/normalized matching operates on normalized FEN tokens.",
            }
        )
    return records, benchmark_sources, errors


# ---------------------------------------------------------------------------
# External HuggingFace dataset inventory (not locally bundled)
# ---------------------------------------------------------------------------
def discover_external_hf_datasets(root: Path) -> list[dict[str, Any]]:
    found: dict[tuple[str, str | None, str | None], dict[str, Any]] = {}
    for rel_file in sorted(list((root / "benchmarks").glob("*.py")) + list((root / "experiments").glob("*.py"))):
        if rel_file.name == "audit_train_test_overlap.py":
            continue
        rel = rel_file.relative_to(root).as_posix()
        try:
            tree = ast.parse(rel_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Name) and func.id == "load_dataset"):
                continue
            args = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            kwargs = {kw.arg: kw.value.value for kw in node.keywords if kw.arg and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)}
            if not args:
                continue
            ds = args[0]
            config = args[1] if len(args) > 1 else kwargs.get("name")
            split = kwargs.get("split")
            streaming = bool(kwargs.get("streaming"))
            key = (ds, config if isinstance(config, str) else None, split if isinstance(split, str) else None)
            if key not in found:
                found[key] = {
                    "dataset": ds,
                    "config": config if isinstance(config, str) else None,
                    "split": split if isinstance(split, str) else None,
                    "streaming": streaming,
                    "used_by": [],
                }
            if rel not in found[key]["used_by"]:
                found[key]["used_by"].append(rel)
    out = sorted(found.values(), key=lambda x: (x["dataset"], str(x["config"]), str(x["split"])))
    eval_like_ids = {
        "TIGER-Lab/MMLU-Pro",
        "HuggingFaceH4/MATH-500",
        "KodCode/KodCode-Light-RL-10K",
        "peiyi9979/Math-Shepherd",
        "Skywork/Skywork-Reward-Preference-80K-v0.2",
        "WildEval/ZebraLogic",
    }
    for item in out:
        item["present_in_repo"] = False
        item["role"] = (
            "external_huggingface_eval_or_held_out_slice"
            if item["dataset"] in eval_like_ids
            else "external_huggingface_dataset_or_train_stream"
        )
        item["note"] = "Loaded at runtime from HuggingFace by scripts; not bundled in data_factory/ or sample_books/, so not auditable offline by this script."
    return out


# ---------------------------------------------------------------------------
# Training source discovery (NEVER touches data_factory/frontier_logs)
# ---------------------------------------------------------------------------
def is_under_frontier(path: Path, frontier_resolved: Path) -> bool:
    try:
        rp = path.resolve()
    except OSError:
        return False
    return rp == frontier_resolved or frontier_resolved in rp.parents


def discover_training_sources(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (included_sources, excluded_files). Walks data_factory/ + sample_books/ only."""
    frontier = (root / "data_factory" / "frontier_logs").resolve()
    data_factory_root = (root / "data_factory").resolve()
    included: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    def walk_base(base_rel: str, category_default: str) -> None:
        base = root / base_rel
        if not base.exists():
            return
        for dirpath, dirnames, filenames in os.walk(base):
            dp = Path(dirpath)
            if is_under_frontier(dp, frontier):
                dirnames[:] = []
                continue
            # Prune forbidden directory BEFORE resolving/statting it; also apply resolved-path
            # filter to every remaining child directory (catches symlinks elsewhere).
            kept_dirs: list[str] = []
            for d in dirnames:
                if d == "__pycache__" or d.startswith("."):
                    continue
                if dp.resolve() == data_factory_root and d == "frontier_logs":
                    continue
                child = dp / d
                if is_under_frontier(child, frontier):
                    continue
                kept_dirs.append(d)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                fp = dp / fname
                rel = fp.relative_to(root).as_posix()
                if is_under_frontier(fp, frontier):
                    continue  # defensive; should never occur because directory was pruned
                suffix = fp.suffix.lower()
                category = category_default
                if rel.startswith("data_factory/"):
                    category = fp.parent.relative_to(root).as_posix()
                if rel in NON_TRAINING_METADATA_FILES:
                    excluded.append({"path": rel, "reason": NON_TRAINING_METADATA_FILES[rel]})
                    continue
                if rel in HELD_OUT_EVAL_FILES or any(rel.startswith(pref) for pref in HELD_OUT_EVAL_PREFIXES):
                    excluded.append({"path": rel, "reason": "held-out evaluation questions/exam (not training data)"})
                    continue
                if suffix in BINARY_EXTENSIONS:
                    excluded.append({"path": rel, "reason": "binary/asset file (not text corpus)"})
                    continue
                if suffix not in TEXT_EXTENSIONS:
                    excluded.append({"path": rel, "reason": f"unsupported extension {suffix or '<none>'} (not text corpus)"})
                    continue
                included.append(
                    {
                        "source": rel,
                        "path": fp,
                        "category": category,
                        "suffix": suffix,
                        "bytes": fp.stat().st_size,
                    }
                )

    walk_base("data_factory", "data_factory")
    walk_base("sample_books", "sample_books")
    return included, excluded


def load_training_streams(
    source: dict[str, Any],
) -> tuple[list[list[str]], list[str], int, int]:
    """Return (token_streams, normalized_question_fields, raw_chars, parse_errors)."""
    text = source["path"].read_text(encoding="utf-8", errors="replace")
    suffix = source["suffix"]
    token_streams: list[list[str]] = []
    field_norms: list[str] = []
    parse_errors = 0
    if suffix == ".jsonl":
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                parse_errors += 1
                token_streams.append(tokenize(line))
                continue
            for s in iter_strings(obj):
                if s.strip():
                    token_streams.append(tokenize(s))
            for _field, val in iter_question_fields(obj):
                nv = norm_text(val)
                if nv:
                    field_norms.append(nv)
    elif suffix == ".json":
        try:
            obj = json.loads(text)
        except Exception:
            parse_errors += 1
            token_streams.append(tokenize(text))
        else:
            for s in iter_strings(obj):
                if s.strip():
                    token_streams.append(tokenize(s))
            for _field, val in iter_question_fields(obj):
                nv = norm_text(val)
                if nv:
                    field_norms.append(nv)
    else:
        token_streams.append(tokenize(text))
    return token_streams, field_norms, len(text), parse_errors


def build_question_set(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Extract all locally auditable held-out benchmark questions and metadata."""
    records: list[dict[str, Any]] = []
    extraction_errors: list[dict[str, Any]] = []
    static_files: list[tuple[str, list[dict[str, Any]], str | None]] = []

    for folder in ("benchmarks", "experiments"):
        folder_path = root / folder
        if not folder_path.exists():
            continue
        for fp in sorted(folder_path.glob("*.py")):
            rel = fp.relative_to(root).as_posix()
            recs, _groups, err = extract_static_benchmark_questions(rel, root)
            if err:
                extraction_errors.append({"file": rel, "error": err})
                continue
            static_files.append((rel, recs, None))
            records.extend(recs)

    eval_records, local_eval_meta, eval_errors = extract_local_eval_json_questions(root)
    records.extend(eval_records)
    extraction_errors.extend(eval_errors)

    # Deduplicate question records within each benchmark set by normalized text.
    by_benchmark_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        nv = norm_text(rec["question"])
        rec["norm"] = nv
        rec["tokens"] = tokenize(rec["question"])
        if not nv:
            continue
        by_benchmark_records[rec["benchmark"]].append(rec)

    normalized_records: list[dict[str, Any]] = []
    benchmark_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for benchmark, recs in by_benchmark_records.items():
        groups_map: dict[str, dict[str, Any]] = {}
        seen_in_bench: set[str] = set()
        for rec in recs:
            g = rec.get("group", "default")
            if g not in groups_map:
                groups_map[g] = {
                    "group": g,
                    "extracted_records": 0,
                    "extraction": rec.get("extraction", "unknown"),
                }
            groups_map[g]["extracted_records"] += 1
            if rec["norm"] in seen_in_bench:
                continue
            seen_in_bench.add(rec["norm"])
            normalized_records.append(rec)
        benchmark_groups[benchmark] = sorted(groups_map.values(), key=lambda x: str(x["group"]))

    # Attach metadata for static benchmark files + local eval files.
    static_ref_by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rel, recs, _err in static_files:
        if recs:
            static_ref_by_file[rel].extend(recs)
    benchmark_meta: dict[str, dict[str, Any]] = {}
    for rel, recs in static_ref_by_file.items():
        unique_norms = {norm_text(r["question"]) for r in recs if norm_text(r["question"])}
        benchmark_meta[rel] = {
            "benchmark": rel,
            "referenced_by": [rel],
            "local_or_external": "local (static prompt literals parsed via AST from repo benchmark/experiment script)",
            "source_dataset_names": [],
            "extracted_records": len(recs),
            "groups": benchmark_groups.get(rel, []),
        }
    for item in local_eval_meta:
        item = dict(item)
        item["extracted_records"] = len(by_benchmark_records.get(item["benchmark"], []))
        benchmark_meta[item["benchmark"]] = item

    # Ensure every benchmark with normalized questions has metadata (e.g. dynamic edge cases).
    for benchmark, recs in by_benchmark_records.items():
        if benchmark not in benchmark_meta:
            benchmark_meta[benchmark] = {
                "benchmark": benchmark,
                "referenced_by": [benchmark],
                "local_or_external": "local",
                "source_dataset_names": [],
                "extracted_records": len(recs),
                "groups": benchmark_groups.get(benchmark, []),
            }

    # Assign global unique-question UIDs by normalized text.
    norm_to_uid: dict[str, str] = {}
    uid_to_norm: dict[str, str] = {}
    uid_benchmarks: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))  # uid -> benchmark -> item ids
    uid_examples: dict[str, dict[str, Any]] = {}
    for rec in normalized_records:
        nv = rec["norm"]
        if nv not in norm_to_uid:
            uid = f"q{len(norm_to_uid) + 1:04d}"
            norm_to_uid[nv] = uid
            uid_to_norm[uid] = nv
            uid_examples[uid] = rec
        uid = norm_to_uid[nv]
        uid_benchmarks[uid][rec["benchmark"]].add(str(rec.get("item_id") or ""))
    # uid_benchmarks is defaultdict-of-defaultdict; normalize to plain dict for typing/serialization.
    uid_benchmarks_plain: dict[str, dict[str, list[str]]] = {
        uid: {b: sorted(vals) for b, vals in bmap.items()} for uid, bmap in uid_benchmarks.items()
    }

    all_unique_norms = set(norm_to_uid.keys())
    benchmark_question_records: dict[str, list[dict[str, Any]]] = {}
    for benchmark in sorted(benchmark_meta.keys()):
        recs = by_benchmark_records.get(benchmark, [])
        seen: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for rec in recs:
            if rec["norm"] in seen:
                continue
            seen.add(rec["norm"])
            deduped.append(rec)
        benchmark_question_records[benchmark] = deduped

    return normalized_records, {
        "norm_to_uid": norm_to_uid,
        "uid_to_norm": uid_to_norm,
        "uid_benchmarks": uid_benchmarks_plain,
        "uid_examples": uid_examples,
        "all_unique_norms": all_unique_norms,
        "benchmark_meta": benchmark_meta,
        "benchmark_question_records": benchmark_question_records,
        "local_eval_meta": local_eval_meta,
        "extraction_errors": extraction_errors,
    }, extraction_errors


def compute_audit(root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    training_sources, excluded_training_files = discover_training_sources(root)
    external_hf = discover_external_hf_datasets(root)
    _records, qset, extraction_errors = build_question_set(root)

    norm_to_uid: dict[str, str] = qset["norm_to_uid"]
    uid_to_norm: dict[str, str] = qset["uid_to_norm"]
    uid_benchmarks: dict[str, dict[str, list[str]]] = qset["uid_benchmarks"]
    uid_examples: dict[str, dict[str, Any]] = qset["uid_examples"]
    benchmark_meta: dict[str, dict[str, Any]] = qset["benchmark_meta"]
    local_eval_meta: list[dict[str, Any]] = qset["local_eval_meta"]

    # Global indices for matching unique questions.
    q13_index: dict[tuple[str, ...], list[str]] = defaultdict(list)
    uid_13grams: dict[str, set[tuple[str, ...]]] = {}
    uid_tokens: dict[str, list[str]] = {}
    prefix2_index: dict[tuple[str, str], list[str]] = defaultdict(list)
    for uid, nv in uid_to_norm.items():
        toks = nv.split(" ") if nv else []
        uid_tokens[uid] = toks
        grams = ngrams_13(toks)
        uid_13grams[uid] = grams
        for gram in grams:
            q13_index[gram].append(uid)
        if len(toks) >= MIN_SUBSTRING_QUESTION_TOKENS:
            prefix2_index[(toks[0], toks[1])].append(uid)

    # Global benchmark-level accumulators.
    benchmark_uids: dict[str, set[str]] = {
        b: {norm_to_uid[rec["norm"]] for rec in recs if rec["norm"] in norm_to_uid}
        for b, recs in qset["benchmark_question_records"].items()
    }
    benchmark_13_uid_hits: dict[str, set[str]] = defaultdict(set)
    benchmark_norm_uid_hits: dict[str, set[str]] = defaultdict(set)
    benchmark_any_uid_hits: dict[str, set[str]] = defaultdict(set)

    matrix: dict[str, dict[str, dict[str, Any]]] = {}
    source_meta: list[dict[str, Any]] = []
    flat_hits: list[dict[str, Any]] = []
    total_tokens = 0

    for source in training_sources:
        rel = source["source"]
        streams, field_norms, chars, parse_errors = load_training_streams(source)
        n_tokens = sum(len(s) for s in streams)
        total_tokens += n_tokens
        s_meta = {
            "source": rel,
            "category": source["category"],
            "kind": source["suffix"].lstrip("."),
            "bytes": source["bytes"],
            "chars": chars,
            "tokens": n_tokens,
            "structured_field_count": len(field_norms),
            "parse_errors": parse_errors,
            "n_string_streams": len(streams),
        }
        source_meta.append(s_meta)

        # Per-source hits keyed by uid.
        hits: dict[str, dict[str, Any]] = {}

        def ensure_hit(uid: str) -> dict[str, Any]:
            if uid not in hits:
                ex = uid_examples[uid]
                hits[uid] = {
                    "uid": uid,
                    "item_id": ex.get("item_id"),
                    "question": ex["question"],
                    "benchmarks": sorted(uid_benchmarks[uid].keys()),
                    "matched_13grams": {},
                    "normalized_match_types": set(),
                    "source_context": None,
                }
            return hits[uid]

        # 1) Normalized-question field equality on structured records.
        for nv in field_norms:
            uid = norm_to_uid.get(nv)
            if uid is not None:
                h = ensure_hit(uid)
                h["normalized_match_types"].add("structured_field_exact")
                if h["source_context"] is None:
                    h["source_context"] = nv[:500]

        # 2) 13-gram and free-text normalized-question substring matching per string stream.
        for toks in streams:
            n = len(toks)
            if n >= NGRAM_N:
                for i in range(n - NGRAM_N + 1):
                    gram = tuple(toks[i : i + NGRAM_N])
                    uids = q13_index.get(gram)
                    if not uids:
                        continue
                    ctx = " ".join(toks[max(0, i - 12) : min(n, i + NGRAM_N + 12)])
                    gram_text = " ".join(gram)
                    for uid in uids:
                        h = ensure_hit(uid)
                        h["matched_13grams"].setdefault(gram_text, None)
                        if h["source_context"] is None:
                            h["source_context"] = ctx[:500]
            if n >= MIN_SUBSTRING_QUESTION_TOKENS:
                for i in range(n - MIN_SUBSTRING_QUESTION_TOKENS + 1):
                    uids = prefix2_index.get((toks[i], toks[i + 1]))
                    if not uids:
                        continue
                    for uid in uids:
                        qt = uid_tokens[uid]
                        end = i + len(qt)
                        if end <= n and toks[i:end] == qt:
                            h = ensure_hit(uid)
                            h["normalized_match_types"].add("text_substring")
                            if h["source_context"] is None:
                                h["source_context"] = " ".join(toks[max(0, i - 8) : min(n, end + 8)])[:500]

        if not hits:
            continue

        source_matrix: dict[str, dict[str, Any]] = {}
        # Group hits by benchmark.
        by_bench: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for uid, h in hits.items():
            for benchmark in uid_benchmarks[uid].keys():
                by_bench[benchmark].append(h)
        for benchmark, bench_hits in sorted(by_bench.items()):
            q13_hits = [h for h in bench_hits if h["matched_13grams"]]
            qnorm_hits = [h for h in bench_hits if h["normalized_match_types"]]
            any_hits = bench_hits
            shared_13_count = sum(len(h["matched_13grams"]) for h in q13_hits)
            examples = []
            for h in sorted(any_hits, key=lambda x: str(x["uid"]))[:8]:
                examples.append(
                    {
                        "uid": h["uid"],
                        "item_id": h["item_id"],
                        "question": h["question"][:400],
                        "matched_13grams": sorted(h["matched_13grams"].keys())[:5],
                        "normalized_match_types": sorted(h["normalized_match_types"]),
                        "source_context": h["source_context"],
                    }
                )
            cell = {
                "questions_13gram_overlap": len(q13_hits),
                "questions_normalized_question_overlap": len(qnorm_hits),
                "questions_any_overlap": len(any_hits),
                "shared_13gram_count": shared_13_count,
                "examples": examples,
            }
            source_matrix[benchmark] = cell
            for h in any_hits:
                uid = h["uid"]
                if h["matched_13grams"]:
                    benchmark_13_uid_hits[benchmark].add(uid)
                if h["normalized_match_types"]:
                    benchmark_norm_uid_hits[benchmark].add(uid)
                benchmark_any_uid_hits[benchmark].add(uid)
                flat_hits.append(
                    {
                        "source": rel,
                        "benchmark": benchmark,
                        "uid": uid,
                        "item_id": h["item_id"],
                        "question": h["question"][:400],
                        "questions_13gram_overlap": bool(h["matched_13grams"]),
                        "normalized_match_types": sorted(h["normalized_match_types"]),
                        "matched_13grams": sorted(h["matched_13grams"].keys())[:10],
                        "source_context": (h["source_context"] or "")[:300],
                    }
                )
        if source_matrix:
            matrix[rel] = source_matrix

    # Per-source totals.
    per_source_totals: list[dict[str, Any]] = []
    for s_meta in source_meta:
        rel = s_meta["source"]
        cells = matrix.get(rel, {})
        uid_any = set()
        uid_13 = set()
        uid_norm = set()
        src_hits = [h for h in flat_hits if h["source"] == rel]
        for h in src_hits:
            uid_any.add(h["uid"])
            if h["questions_13gram_overlap"]:
                uid_13.add(h["uid"])
            if h["normalized_match_types"]:
                uid_norm.add(h["uid"])
        per_source_totals.append(
            {
                **s_meta,
                "benchmarks_with_overlap": len(cells),
                "unique_questions_overlapped": len(uid_any),
                "unique_questions_13gram_overlapped": len(uid_13),
                "unique_questions_normalized_overlapped": len(uid_norm),
                "overlap_cells": len(cells),
            }
        )

    # Per-benchmark totals.
    per_benchmark_totals: list[dict[str, Any]] = []
    for benchmark in sorted(benchmark_meta.keys()):
        meta = benchmark_meta[benchmark]
        uids = benchmark_uids.get(benchmark, set())
        q_records = qset["benchmark_question_records"].get(benchmark, [])
        with_13 = len(uids & benchmark_13_uid_hits[benchmark])
        with_norm = len(uids & benchmark_norm_uid_hits[benchmark])
        with_any = len(uids & benchmark_any_uid_hits[benchmark])
        with_13_available = sum(1 for u in uids if uid_13grams.get(u))
        overlap_sources = sorted(src for src, cells in matrix.items() if benchmark in cells)
        per_benchmark_totals.append(
            {
                "benchmark": benchmark,
                "referenced_by": meta.get("referenced_by", []),
                "local_or_external": meta.get("local_or_external", "local"),
                "source_dataset_names": meta.get("source_dataset_names", []),
                "extracted_records": meta.get("extracted_records", len(q_records)),
                "duplicate_normalized_records_dropped": max(0, meta.get("extracted_records", len(q_records)) - len(uids)),
                "total_questions": len(uids),
                "questions_with_13grams_defined": with_13_available,
                "questions_with_13gram_overlap": with_13,
                "questions_with_normalized_question_overlap": with_norm,
                "questions_with_any_overlap": with_any,
                "clean_questions": len(uids) - with_any,
                "clean_pct": round(100.0 * (len(uids) - with_any) / len(uids), 2) if uids else 100.0,
                "overlapping_sources": overlap_sources,
                "groups": meta.get("groups", []),
            }
        )

    # Grand totals (unique normalized questions across all benchmarks).
    all_uids = set().union(*benchmark_uids.values()) if benchmark_uids else set()
    global_13 = set().union(*benchmark_13_uid_hits.values()) if benchmark_13_uid_hits else set()
    global_norm = set().union(*benchmark_norm_uid_hits.values()) if benchmark_norm_uid_hits else set()
    global_any = set().union(*benchmark_any_uid_hits.values()) if benchmark_any_uid_hits else set()
    grand_totals = {
        "benchmark_sets_audited_locally": len(benchmark_meta),
        "total_question_records_extracted_sum_across_benchmarks": sum(
            len(v) for v in qset["benchmark_question_records"].values()
        ),
        "unique_normalized_questions_total": len(all_uids),
        "unique_questions_with_13grams_defined": sum(1 for u in all_uids if uid_13grams.get(u)),
        "unique_questions_with_13gram_overlap": len(global_13),
        "unique_questions_with_normalized_question_overlap": len(global_norm),
        "unique_questions_with_any_overlap": len(global_any),
        "unique_questions_clean": len(all_uids) - len(global_any),
        "unique_questions_clean_pct": round(100.0 * (len(all_uids) - len(global_any)) / max(len(all_uids), 1), 2),
        "total_question_overlap_hit_records": len(flat_hits),
        "training_sources_scanned": len(training_sources),
        "training_source_tokens_total": total_tokens,
    }

    external_eval_candidates = [
        item
        for item in external_hf
        if item["role"] == "external_huggingface_eval_or_held_out_slice"
    ]

    audit = {
        "audit_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "root": ".",
        "compute": "CPU only (0.0 GB GPU); no MLX/model loaded",
        "elapsed_s": None,  # filled below
        "definitions": {
            "ngram_n": NGRAM_N,
            "normalization": "NFKC not used; lowercase + re.findall(r'[a-z0-9]+', text.lower()), matching living_mind/factory_trainer.py and experiments/fetch_academic_datasets.py",
            "13gram_overlap_definition": "A benchmark question overlaps a training source if ANY exact 13-token sequence of the normalized question appears contiguously in a normalized training string/stream. Questions shorter than 13 tokens have zero 13-grams by definition.",
            "normalized_question_overlap_definition": "Full normalized benchmark question equals a normalized question/prompt/q/problem field of a structured training record (structured_field_exact) OR appears as a contiguous token subsequence inside a training string (text_substring) for questions with >= 4 tokens. Shorter questions rely on structured_field_exact only, preventing trivial 1-token matches such as 'hi'.",
            "aggregation": "Counts per benchmark use unique normalized questions; counts per source count unique normalized questions hit in that source; source x benchmark matrix cells are sparse (only nonzero cells stored) with per-cell no. of overlapped questions and shared 13-gram count.",
            "question_text_only": "Only benchmark QUESTION/PROMPT text is audited; benchmark answer leakage, semantic fact leakage, and paraphrases below exact 13-gram length are NOT measured by this audit.",
        },
        "exclusion_policy": {
            "frontier_logs": {
                "path": "data_factory/frontier_logs",
                "excluded_by_resolved_path": True,
                "files_read": 0,
                "note": "Directory is pruned from os.walk before traversal/reading; no file inside it is listed, opened, or quoted.",
            },
            "excluded_data_factory_files": excluded_training_files,
            "excluded_training_generator_variables": [
                "experiments/build_deepseek_props.py::PROP_TASKS (training data-generation prompts, not held-out benchmark questions)",
                "experiments/run_massive_book_mastery.py::keep_anchors (training anchors for temporal update lobe, not held-out questions)",
                "experiments/train_qwen4_critical_thinking.py chess calibration pairs (derived from training blunder/critic decks; not static literal question list)",
            ],
            "out_of_scope_question_locations": [
                "Questions embedded inside living_mind/ Python modules (e.g. living_mind/shadow_forge.py Flappy Bird / Neon Asteroid Dodger arena tasks) are not in benchmarks/ or experiments/ and are not audited here.",
                "Runtime-generated routing stress prompts in benchmarks/bench_router_500.py (160 generated subfield queries + hijack queries) are not static literals; only its static casual_ood list (20 prompts) is audited.",
            ],
        },
        "datasets_inventory": {
            "local_training_sources": {
                "path_roots": ["data_factory/ (excluding frontier_logs/)", "sample_books/"],
                "source_file_count": len(training_sources),
                "text_bytes": sum(s["bytes"] for s in training_sources),
                "tokens_total": total_tokens,
                "note": "All locally present text/code/json/jsonl training decks and book corpora in data_factory/ + sample_books/; manifests/docs and held-out eval files excluded explicitly.",
            },
            "local_held_out_eval_question_sets": [
                {
                    "benchmark": item["benchmark"],
                    "questions": next(
                        (bt["total_questions"] for bt in per_benchmark_totals if bt["benchmark"] == item["benchmark"]),
                        0,
                    ),
                    "referenced_by": item.get("referenced_by", []),
                    "source_dataset_names": item.get("source_dataset_names", []),
                    "note": item.get("note", ""),
                }
                for item in local_eval_meta
            ],
            "external_huggingface_datasets_detected": external_hf,
            "external_huggingface_eval_datasets_not_audited": [
                {
                    "dataset": item["dataset"],
                    "config": item["config"],
                    "split": item["split"],
                    "used_by": item["used_by"],
                    "present_in_repo": False,
                    "note": item["note"],
                }
                for item in external_eval_candidates
            ],
            "local_vs_external_summary": (
                "Locally present and audited: all training decks in data_factory/ + sample_books/, plus locally snapshotted eval questions "
                "(data_factory/academic/eval/*.json, codex_of_valdris_exam.json, chess puzzles_eval_*.json) and static prompt literals in "
                "benchmarks/ + experiments/. External HuggingFace eval datasets (e.g. MMLU-Pro test, MATH-500 test, KodCode streamed slices, "
                "Math-Shepherd, Skywork-Reward, ZebraLogic) are loaded at runtime by benchmark scripts but are not stored in this repo; they are NOT audited offline."
            ),
        },
        "benchmark_question_sources": [benchmark_meta[b] for b in sorted(benchmark_meta.keys())],
        "training_sources": source_meta,
        "source_x_benchmark_matrix": matrix,
        "per_source_totals": per_source_totals,
        "per_benchmark_totals": per_benchmark_totals,
        "grand_totals": grand_totals,
        "question_overlap_hits": flat_hits,
        "extraction_errors": extraction_errors,
        "limitations": [
            "External HuggingFace evaluation datasets (MMLU-Pro test, MATH-500 test, KodCode-Light-RL-10K held-out slices, Math-Shepherd, Skywork-Reward, ZebraLogic, etc.) are streamed at runtime and not stored locally; this audit cannot verify their train/test overlap.",
            "Benchmark question sets built dynamically at runtime (bench_router_500 generated queries, bench_macro_vs_separate external eval loaders, run_overnight_factory streamed eval slices, run_wave4_star_expansion streamed MMLU-Pro) are not statically extractable; only local literal/static question lists are audited.",
            "Questions embedded inside living_mind/ (e.g. shadow_forge arena prompts) are outside the requested benchmarks/ + experiments/ scope.",
            "Only surface-form overlap is measured: exact 13-token n-grams and normalized full-question matches. Semantic paraphrase leakage, fact leakage, answer leakage, or shorter n-gram overlap (e.g. 8-grams) are not measured. A clean question still tests facts from books that may contain the underlying answer passages.",
            "13-gram overlap is defined only for questions with at least 13 normalized tokens; shorter questions (e.g. 'hi', short math statements, FEN strings) are covered only by normalized-question matching.",
            "Training json/jsonl records are scanned via all string values; this includes code, answers, reasoning traces, and prompts, which is appropriate for surface-form leakage but means code identifiers/comments can collide with natural-language questions.",
            "f-string benchmark prompts are normalized with dynamic expression placeholders (e.g. after_exports), so text spanning an interpolation is approximated coherently for both train/eval gaming scripts.",
            "Chess held-out puzzles are audited using FEN position text as the 'question'; puzzle ID/move-sequence duplication should also be checked separately if desired (note: puzzles_eval_24 is a subset of puzzles_eval_heldout).",
            "Data_factory/gaming_aaa/qwen4_after_verified/after_*.py are included as local training-ready text decks per the requested data_factory scan, though they may be model outputs from evaluation prompts; their inclusion/exclusion should be reviewed if used for a new training run.",
            "Local eval snapshots in data_factory/academic/eval are audited as held-out benchmark questions; the experiment script only uses the first 40 of each 50, while this audit checks all 50 in each local file.",
            "Some local eval files contain duplicate normalized question text with different options/answers (observed: mmlu_pro_biology_50.json has two records whose questions normalize identically); per-benchmark totals dedupe by normalized question and report duplicate_normalized_records_dropped.",
        ],
        "audit_snapshot_warnings": {
            "extraction_errors": extraction_errors,
            "benchmark_python_files_considered": sorted(
                fp.name
                for folder in ("benchmarks", "experiments")
                for fp in (root / folder).glob("*.py")
            ),
        },
    }
    audit["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return audit


# ---------------------------------------------------------------------------
# Markdown report rendering
# ---------------------------------------------------------------------------
def _md_escape(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def render_markdown(audit: dict[str, Any]) -> str:
    lines: list[str] = []
    a = lines.append
    gt = audit["grand_totals"]
    defs = audit["definitions"]
    inv = audit["datasets_inventory"]

    a("# Train/Test Overlap Audit — Living Mind (13-Gram + Normalized-Question)")
    a("")
    a(f"- **Generated (UTC):** {audit['generated_at_utc']}")
    a("- **Compute:** CPU only (`0.0 GB` GPU); no MLX model loaded.")
    a("- **Branch / scope:** local repository snapshot; `data_factory/frontier_logs/` excluded by resolved path and **never read or quoted**.")
    a("- **Audited artifacts:** `benchmarks/audit_train_test_overlap.py` → `results/overlap_audit.json`, `results/OVERLAP_AUDIT.md`")
    a("")
    a("## Headline Results")
    a("")
    a(f"- **Training sources scanned:** {gt['training_sources_scanned']} text/code files, **{gt['training_source_tokens_total']:,}** normalized tokens.")
    a(f"- **Local held-out benchmark question sets audited:** {gt['benchmark_sets_audited_locally']}")
    a(f"- **Total normalized benchmark questions audited (unique across sets):** **{gt['unique_normalized_questions_total']}**")
    a(f"  - with a defined 13-gram window: {gt['unique_questions_with_13grams_defined']} (questions shorter than 13 tokens have no 13-grams)")
    a(f"- **Unique questions with ≥1 exact 13-gram overlap:** **{gt['unique_questions_with_13gram_overlap']}**")
    a(f"- **Unique questions with normalized-question overlap:** **{gt['unique_questions_with_normalized_question_overlap']}**")
    a(f"- **Unique questions with ANY overlap (13-gram or normalized):** **{gt['unique_questions_with_any_overlap']} / {gt['unique_normalized_questions_total']}** ({round(100.0 * gt['unique_questions_with_any_overlap'] / max(gt['unique_normalized_questions_total'], 1), 2)}%)")
    a(f"- **Clean questions (no overlap detected):** **{gt['unique_questions_clean']} / {gt['unique_normalized_questions_total']}** ({gt['unique_questions_clean_pct']}%)")
    a(f"- **Total source×benchmark question overlap hit records:** {gt['total_question_overlap_hit_records']}")
    a(f"- **External HuggingFace eval datasets not present locally / not audited:** {len(inv['external_huggingface_eval_datasets_not_audited'])}")
    a("")
    a("## Key Findings")
    a("")
    overlapping_benchmarks = [row for row in audit["per_benchmark_totals"] if row["questions_with_any_overlap"]]
    if not overlapping_benchmarks:
        a("- No exact 13-gram or normalized-question overlap was detected for any locally auditable benchmark question.")
    else:
        for row in overlapping_benchmarks:
            a(
                f"- `{row['benchmark']}`: **{row['questions_with_any_overlap']} / {row['total_questions']}** questions overlap "
                f"(13-gram: {row['questions_with_13gram_overlap']}, normalized-question: {row['questions_with_normalized_question_overlap']}); "
                f"sources: {', '.join(f'`{s}`' for s in row['overlapping_sources'])}."
            )
        a(f"- Overall: **{gt['unique_questions_with_any_overlap']} / {gt['unique_normalized_questions_total']}** unique audited questions overlap any local training source "
          f"({gt['unique_questions_clean_pct']}% clean); **{gt['unique_questions_with_normalized_question_overlap']}** have a normalized-question match.")
        a("- Interpretation: inspect the examples below. Surface 13-gram hits can come from shared boilerplate/template/telemetry strings (e.g., Blender script telemetry code) "
          "or from a question deliberately quoting source text (e.g., a KJV verse phrase); they do not by themselves prove benchmark answer leakage.")
    a("")
    a("## Definitions & Method")
    a("")
    a(f"- **Normalization:** {defs['normalization']}.")
    a(f"- **13-gram overlap:** {defs['13gram_overlap_definition']}")
    a(f"- **Normalized-question overlap:** {defs['normalized_question_overlap_definition']}")
    a(f"- **Aggregation:** {defs['aggregation']}")
    a(f"- **Question text only:** {defs['question_text_only']}")
    a("- **Frontier logs isolation:** `data_factory/frontier_logs` is pruned from `os.walk` before traversal and checked by resolved path; **0 files read**.")
    a("")
    a("## Datasets: Local vs External HuggingFace")
    a("")
    local_train = inv["local_training_sources"]
    a(f"### Local Training Data (audited)")
    a("")
    a(f"- Roots: `{', '.join(local_train['path_roots'])}`")
    a(f"- Files scanned: **{local_train['source_file_count']}**, text bytes: **{local_train['text_bytes']:,}**, normalized tokens: **{local_train['tokens_total']:,}**")
    a("- Excluded from training scan: `data_factory/frontier_logs/` (never touched), held-out eval files (`data_factory/academic/eval/*`, `codex_of_valdris_exam.json`, `puzzles_eval_*.json`), metadata/docs/manifests, and binary assets (`.glb/.fbx/.png`). See JSON `exclusion_policy.excluded_data_factory_files` for the complete list.")
    a("")
    a("### Locally Present Held-Out Eval Question Sets (audited)")
    a("")
    a("| Benchmark / Eval File | Questions | Referenced By | Source Dataset(s) |")
    a("| --- | ---: | --- | --- |")
    for item in inv["local_held_out_eval_question_sets"]:
        a(f"| `{item['benchmark']}` | {item['questions']} | {_md_escape(', '.join(item['referenced_by']))} | {_md_escape(', '.join(item['source_dataset_names']) or '—')} |")
    a("")
    a("### External HuggingFace Datasets (loaded at runtime, NOT present locally, NOT audited)")
    a("")
    a("| Dataset | Config | Split | Used By | Role |")
    a("| --- | --- | --- | --- | --- |")
    for item in inv["external_huggingface_datasets_detected"]:
        a(f"| `{item['dataset']}` | {_md_escape(item['config'] or '—')} | {_md_escape(item['split'] or '—')} | {_md_escape(', '.join(item['used_by']))} | {item['role']} |")
    a("")
    a(f"_{inv['local_vs_external_summary']}_")
    a("")
    a("## Per-Benchmark Results (Denominators Explicit)")
    a("")
    a("| Benchmark | Questions | With 13-grams defined | 13-gram overlap Qs | Normalized-Q overlap Qs | Any overlap Qs | Clean Qs | Clean % | Overlapping sources |")
    a("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for row in audit["per_benchmark_totals"]:
        a(
            f"| `{row['benchmark']}` | {row['total_questions']} | {row['questions_with_13grams_defined']} | "
            f"{row['questions_with_13gram_overlap']} | {row['questions_with_normalized_question_overlap']} | "
            f"{row['questions_with_any_overlap']} | {row['clean_questions']} | {row['clean_pct']:.2f}% | "
            f"{len(row['overlapping_sources'])} |"
        )
    a("")
    dup_rows = [row for row in audit["per_benchmark_totals"] if row.get("duplicate_normalized_records_dropped", 0) > 0]
    if dup_rows:
        a("Duplicate-normalized-question records within a benchmark set are counted once (shown as `extracted_records` in JSON): "
          + "; ".join(f"`{row['benchmark']}` dropped {row['duplicate_normalized_records_dropped']} duplicate(s)" for row in dup_rows) + ".")
        a("")
    a("## Per-Source Results")
    a("")
    a("All locally scanned training sources are listed below (including zero-overlap sources) so denominators are fully transparent.")
    a("")
    a("| Training Source | Category | Kind | Tokens | Benchmarks w/ overlap | Unique Qs overlapped | 13-gram Qs | Norm-Q Qs |")
    a("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in sorted(audit["per_source_totals"], key=lambda r: (-r["unique_questions_overlapped"], r["source"])):
        a(
            f"| `{row['source']}` | {row['category']} | {row['kind']} | {row['tokens']:,} | "
            f"{row['benchmarks_with_overlap']} | {row['unique_questions_overlapped']} | "
            f"{row['unique_questions_13gram_overlapped']} | {row['unique_questions_normalized_overlapped']} |"
        )
    a("")
    a("## Nonzero Source × Benchmark Overlap Matrix")
    a("")
    matrix = audit["source_x_benchmark_matrix"]
    if not matrix:
        a("No exact 13-gram or normalized-question overlap was detected in any audited source×benchmark cell.")
        a("")
    else:
        a("| Training Source | Benchmark | 13-gram Qs | Normalized-Q Qs | Any Qs | Unique shared 13-grams |")
        a("| --- | --- | ---: | ---: | ---: | ---: |")
        for src in sorted(matrix.keys()):
            for bench in sorted(matrix[src].keys()):
                cell = matrix[src][bench]
                a(
                    f"| `{src}` | `{bench}` | {cell['questions_13gram_overlap']} | "
                    f"{cell['questions_normalized_question_overlap']} | {cell['questions_any_overlap']} | {cell['shared_13gram_count']} |"
                )
        a("")
        a("## Overlap Examples (Evidence)")
        a("")
        shown = 0
        for hit in audit["question_overlap_hits"]:
            if shown >= 40:
                a(f"_… {len(audit['question_overlap_hits']) - shown} more hit records are in `results/overlap_audit.json`._")
                break
            shown += 1
            a(f"### {hit['uid']} — `{hit['source']}` ↔ `{hit['benchmark']}` (item `{hit['item_id']}`)")
            a("")
            a(f"- **Benchmark question:** {_md_escape(hit['question'][:320])}")
            a(f"- **Match types:** 13-gram={hit['questions_13gram_overlap']}; normalized={', '.join(hit['normalized_match_types']) or 'none'}")
            if hit["matched_13grams"]:
                a(f"- **Matched 13-gram(s) (up to 10):** " + "; ".join(f"`{_md_escape(g)}`" for g in hit["matched_13grams"]))
            if hit["source_context"]:
                a(f"- **Source context:** `{_md_escape(hit['source_context'][:300])}`")
            a("")
    a("## Limitations & Honest Caveats")
    a("")
    for lim in audit["limitations"]:
        a(f"- {lim}")
    a("")
    if audit["extraction_errors"]:
        a("## Extraction Errors")
        a("")
        for err in audit["extraction_errors"]:
            a(f"- `{err['file']}`: {_md_escape(err['error'])}")
        a("")
    a("## Reproduction")
    a("")
    a("```bash")
    a("PYTHONPATH=. .venv/bin/python benchmarks/audit_train_test_overlap.py")
    a("# dry run (no files written):")
    a("PYTHONPATH=. .venv/bin/python benchmarks/audit_train_test_overlap.py --dry-run")
    a("```")
    a("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="CPU-only 13-gram & normalized-question train/test overlap audit")
    parser.add_argument("--root", type=str, default=None, help="Repository root (defaults to parent of benchmarks/)")
    parser.add_argument("--out-json", type=str, default="results/overlap_audit.json")
    parser.add_argument("--out-md", type=str, default="results/OVERLAP_AUDIT.md")
    parser.add_argument("--dry-run", action="store_true", help="Compute and validate in memory; do not write output files")
    args = parser.parse_args()

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    audit = compute_audit(root)
    json_text = json.dumps(audit, ensure_ascii=False, indent=2)
    # Validate JSON round-trip always, even in dry-run.
    parsed = json.loads(json_text)
    md_text = render_markdown(audit)

    gt = audit["grand_totals"]
    print("=== TRAIN/TEST OVERLAP AUDIT (CPU only, 0.0 GB GPU) ===")
    print(f"Training sources scanned : {gt['training_sources_scanned']} ({gt['training_source_tokens_total']:,} tokens)")
    print(f"Benchmark sets audited   : {gt['benchmark_sets_audited_locally']}")
    print(f"Unique questions audited : {gt['unique_normalized_questions_total']} (13-gram defined: {gt['unique_questions_with_13grams_defined']})")
    print(f"13-gram overlap Qs       : {gt['unique_questions_with_13gram_overlap']}")
    print(f"Normalized-Q overlap Qs  : {gt['unique_questions_with_normalized_question_overlap']}")
    print(f"Any overlap Qs           : {gt['unique_questions_with_any_overlap']} / {gt['unique_normalized_questions_total']} ({gt['unique_questions_clean_pct']}% clean)")
    print(f"External HF eval sets not audited: {len(audit['datasets_inventory']['external_huggingface_eval_datasets_not_audited'])}")
    print(f"frontier_logs files read : 0 (excluded by resolved path)")
    print(f"Elapsed                  : {audit['elapsed_s']} s")
    for row in audit["per_benchmark_totals"]:
        if row["questions_with_any_overlap"] or row["total_questions"]:
            print(
                f"  [{row['benchmark']}] qs={row['total_questions']} "
                f"13gram={row['questions_with_13gram_overlap']} norm={row['questions_with_normalized_question_overlap']} "
                f"any={row['questions_with_any_overlap']}"
            )

    if args.dry_run:
        print("[DRY RUN] Validated JSON + Markdown in memory; no files written.")
        return 0

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    if not out_json.is_absolute():
        out_json = root / out_json
    if not out_md.is_absolute():
        out_md = root / out_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json_text, encoding="utf-8")
    out_md.write_text(md_text, encoding="utf-8")
    print(f"[WROTE] {out_json.relative_to(root).as_posix()} ({len(json_text):,} bytes)")
    print(f"[WROTE] {out_md.relative_to(root).as_posix()} ({len(md_text):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
