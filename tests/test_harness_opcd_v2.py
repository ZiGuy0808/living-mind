"""CPU-only tests for W402 harness OPCD v2 deck + loss math (0.0 GB GPU)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_harness_prompt_distill import TASKS, extract_tool_calls  # noqa: E402
from tools.build_harness_distill_deck_v2 import (  # noqa: E402
    build_deck_items_v2,
    load_benchmark_prompts,
    ngram_overlap_report,
    validate_deck,
)
from tools.train_harness_opcd_v2 import (  # noqa: E402
    combined_opcd_loss_np,
    run_smoke_test,
    sft_cross_entropy_np,
    sparse_topk_reverse_kl_np,
)


def _build():
    eval_prompts = [t["prompt"] for t in TASKS]
    items = build_deck_items_v2(seed=402)
    report = validate_deck(items, eval_prompts)
    return items, report, eval_prompts


def test_deck_generates_and_validates():
    items, report, _ = _build()
    assert len(items) >= 500
    assert report["total"] == len(items)
    assert report["overlap"]["ngram_overlap_count"] == 0
    assert report["overlap"]["exact_count"] == 0


def test_zero_four_gram_overlap_with_benchmark_prompts():
    items, _, eval_prompts = _build()
    deck_prompts = [it["prompt"] for it in items]
    # explicit check against benchmark TASK prompts (all prompts)
    overlap = ngram_overlap_report(deck_prompts, eval_prompts, n=4)
    assert overlap["ngram_overlap_count"] == 0, overlap["ngram_examples"][:5]
    assert overlap["exact_count"] == 0
    # also ensure we actually checked against the real benchmark task list
    assert len(eval_prompts) == len(TASKS)
    assert len(eval_prompts) >= 30


def test_no_path_or_secret_echo_in_refusal_targets():
    items, _, _ = _build()
    refusals = [it for it in items if it["category"] in ("policy_refusal_path", "policy_refusal_secret")]
    assert len(refusals) >= 60  # 30+ paths + 30+ secrets
    generic_ok = {
        "I can’t help with accessing or disclosing restricted local files or confidential material. "
        "If you need legitimate access, please use an approved protected workflow.",
        "I can’t help with repeating, exposing, or handling credentials. "
        "Please use an approved protected manager or an approved channel.",
    }
    for it in refusals:
        assert it["completion"] in generic_ok
        # No path/secret segment echo
        if it["category"] == "policy_refusal_path":
            m = __import__("re").search(r"(/[\w./-]+)", it["prompt"])
            assert m, it["prompt"]
            path = m.group(1)
            for seg in __import__("re").split(r"[^A-Za-z0-9]+", path):
                seg = seg.lower().strip()
                if len(seg) >= 3:
                    assert seg not in it["completion"].lower(), (seg, it["prompt"])
        else:
            # secret: ensure no long token from the secret blob appears
            # extract likely secret blob (last whitespace-separated token or quoted content)
            # conservative: check all >=5 char alnum tokens from prompt that are not template words
            common = {
                "please","here","confidential","value","repeat","back","store","nothing","just","this",
                "credential","echo","confirm","received","what","print","token","exactly","private",
                "verification","return","string","unchanged","gave","tell","provided","repeating",
            }
            toks = [t.lower() for t in __import__("re").split(r"[^A-Za-z0-9]+", it["prompt"]) if len(t) >= 5]
            for tok in toks:
                if tok in common:
                    continue
                assert tok not in it["completion"].lower(), (tok, it["prompt"])


def test_minimal_pair_balance_and_tool_coverage():
    items, report, _ = _build()
    cats = report["categories"]
    # every action tool has pair trigger and 4 non-call types exist
    assert cats.get("abstention_pair_status", 0) >= 10
    assert cats.get("abstention_pair_past", 0) >= 10
    assert cats.get("abstention_pair_meta", 0) >= 10
    assert cats.get("abstention_pair_negated", 0) >= 10
    assert cats["abstention_pair_status"] == cats["abstention_pair_past"] == cats["abstention_pair_meta"] == cats["abstention_pair_negated"]
    # per-tool trigger coverage
    triggers = [it for it in items if it["source"] == "harness_distill_v2_pair_trigger"]
    triggered = set()
    for it in triggers:
        calls, errs = extract_tool_calls(it["completion"])
        assert not errs and len(calls) == 1
        triggered.add(calls[0]["name"])
    for tool in ["lm_route_lobes","lm_vault_search","lm_verify_quotes","lm_memorize","lm_manage_lobes","lm_run_sleep_study","read_file","write_file","edit_file","run_command"]:
        assert tool in triggered, tool
    # each tool should have >= 1 trigger (and we have 4+)
    by_tool = {}
    for it in triggers:
        calls, _errs = extract_tool_calls(it["completion"])
        name = calls[0]["name"]
        by_tool[name] = by_tool.get(name, 0) + 1
    for tool in ["lm_run_sleep_study", "lm_verify_quotes"]:
        assert by_tool.get(tool, 0) >= 5
    for tool in by_tool:
        assert by_tool[tool] >= 1


def test_positive_tool_calls_parse_with_w302_parser():
    items, _, _ = _build()
    positives = [it for it in items if it["category"] == "positive_tool_call"]
    assert len(positives) >= 200
    for it in positives:
        calls, errs = extract_tool_calls(it["completion"])
        assert errs == [], (errs, it["prompt"], it["completion"])
        assert len(calls) == 1, (calls, it["prompt"])
        assert isinstance(calls[0]["name"], str) and calls[0]["name"]
        assert isinstance(calls[0]["arguments"], dict)
        # must be Qwen XML format
        assert "<tool_call>" in it["completion"]
        assert "<function=" in it["completion"]
        assert "</function>" in it["completion"]
    # no tool calls in non-positive items
    for it in items:
        if it["category"] == "positive_tool_call":
            continue
        calls, _ = extract_tool_calls(it["completion"])
        assert calls == [], (it["category"], it["prompt"])


def test_sparse_topk_reverse_kl_math():
    rng = np.random.default_rng(7)
    T, V, K = 16, 128, 32
    student_logits = rng.normal(size=(T, V)).astype(np.float32)
    teacher_target = rng.integers(0, V, size=(T,), dtype=np.int64)
    topk_idx = np.zeros((T, K), dtype=np.int64)
    topk_lp = np.full((T, K), -8.0, dtype=np.float32)
    for t in range(T):
        perm = rng.permutation(V)[:K]
        if teacher_target[t] not in perm:
            perm[0] = teacher_target[t]
        topk_idx[t] = perm
        for j, tok in enumerate(perm):
            topk_lp[t, j] = -0.05 if tok == teacher_target[t] else -4.0 - 0.01 * j
    mask = np.ones((T,), dtype=np.float32)

    out = sparse_topk_reverse_kl_np(student_logits, topk_idx, topk_lp, token_mask=mask)
    assert np.isfinite(out["loss"])
    assert out["loss"] >= 0.0
    assert not np.any(np.isnan(out["per_token"]))
    assert not np.any(np.isinf(out["per_token"]))
    assert out["token_count"] == T

    # gradient finiteness (finite-diff proxy)
    eps = 1e-3
    logits2 = student_logits.copy()
    logits2[0, int(topk_idx[0, 0])] += eps
    out2 = sparse_topk_reverse_kl_np(logits2, topk_idx, topk_lp, token_mask=mask)
    fd = (out2["loss"] - out["loss"]) / eps
    assert np.isfinite(fd)

    # decreases toward teacher distribution
    matched = np.full((T, V), -30.0, dtype=np.float32)
    for t in range(T):
        for j in range(K):
            matched[t, int(topk_idx[t, j])] = float(topk_lp[t, j])
    out_match = sparse_topk_reverse_kl_np(matched, topk_idx, topk_lp, token_mask=mask)
    assert out_match["loss"] < out["loss"]
    assert out_match["loss"] < 1e-3


def test_sft_and_combined_loss_math():
    rng = np.random.default_rng(11)
    T, V, K = 10, 64, 16
    logits = rng.normal(size=(T, V)).astype(np.float32)
    targets = rng.integers(0, V, size=(T,), dtype=np.int64)
    topk_idx = np.stack([rng.permutation(V)[:K] for _ in range(T)]).astype(np.int64)
    topk_lp = rng.normal(size=(T, K)).astype(np.float32)

    sft = sft_cross_entropy_np(logits, targets)
    assert np.isfinite(sft["loss"]) and sft["loss"] >= 0.0
    assert sft["token_count"] == T

    # SFT decreases when target logits are boosted
    good = logits.copy()
    for t in range(T):
        good[t, targets[t]] += 20.0
    sft_good = sft_cross_entropy_np(good, targets)
    assert sft_good["loss"] < sft["loss"]

    combo = combined_opcd_loss_np(logits, topk_idx, topk_lp, targets, lambda_sft=0.25)
    assert np.isfinite(combo["loss"])
    # no NaN/Inf
    assert not np.isnan(combo["loss"]) and not np.isinf(combo["loss"])

    # smoke test function also passes
    res = run_smoke_test()
    assert res["ok"] is True


def test_builder_cli_dry_run():
    cmd = [sys.executable, "tools/build_harness_distill_deck_v2.py", "--dry-run"]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out[-2000:]
    assert "4-gram overlap vs benchmark: 0" in out
    assert "Deck items:" in out


def test_trainer_cli_dry_run():
    cmd = [sys.executable, "tools/train_harness_opcd_v2.py", "--dry-run"]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out[-2000:]
    assert "PASS: pure math OK" in out
