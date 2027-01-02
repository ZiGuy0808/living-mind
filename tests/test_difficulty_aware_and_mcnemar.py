"""CPU-only tests for W403: exact McNemar, Wilson CI, difficulty bucketing, pack_sequences=False."""
from __future__ import annotations

import math
import sys
from pathlib import Path

# Ensure repo root is importable when running pytest from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_uncapped_paired_eval import (
    compute_paired_report,
    contingency_from_rows,
    exact_mcnemar_pvalue,
    harmonic_mean,
    wilson_ci,
)
from tools.train_difficulty_aware_lora import (
    apply_nll_anchor_weight,
    bucket_for_p_solve,
    build_training_dataset,
    enforce_pack_sequences_false,
    select_trace_for_bucket,
    synthetic_rollouts_for_question,
)


def test_mcnemar_exact_reference_values():
    # b=12, c=2 -> p ≈ 0.0129 (exact binomial two-sided)
    p = exact_mcnemar_pvalue(12, 2)
    assert abs(p - 0.012939453125) < 1e-9
    assert abs(p - 0.0129) < 5e-4

    # b=5, c=5 -> p = 1.0
    assert exact_mcnemar_pvalue(5, 5) == 1.0

    # b=0, c=0 -> p = 1.0
    assert exact_mcnemar_pvalue(0, 0) == 1.0


def test_mcnemar_symmetry_and_bounds():
    assert exact_mcnemar_pvalue(2, 12) == exact_mcnemar_pvalue(12, 2)
    p = exact_mcnemar_pvalue(1, 9)
    assert 0.0 <= p <= 1.0
    # small discordant n should be larger p than very imbalanced
    assert exact_mcnemar_pvalue(1, 1) > exact_mcnemar_pvalue(1, 19)


def test_wilson_ci_bounds_and_known_range():
    lo, hi = wilson_ci(90, 100)
    assert 0.0 <= lo < hi <= 1.0
    # 90/100 Wilson 95% (z=1.96) = [0.8256327, 0.9447715]
    assert abs(lo - 0.8256326956323347) < 1e-9
    assert abs(hi - 0.9447714583868639) < 1e-9

    # edge cases
    lo0, hi0 = wilson_ci(0, 100)
    assert lo0 == 0.0
    assert 0.0 < hi0 < 0.05
    lo1, hi1 = wilson_ci(100, 100)
    assert 0.95 < lo1 < 1.0
    assert hi1 >= 0.9999999999

    # degenerate n=0
    assert wilson_ci(0, 0) == (0.0, 0.0)


def test_contingency_from_rows():
    base = [{"ok": True}, {"ok": False}, {"ok": True}, {"ok": False}]
    lora = [{"ok": True}, {"ok": True}, {"ok": False}, {"ok": False}]
    c = contingency_from_rows(base, lora)
    assert c == {"a": 1, "b": 1, "c": 1, "d": 1, "n": 4}


def test_difficulty_bucketing_policy():
    assert bucket_for_p_solve(5/6, k=6) == "easy"
    assert bucket_for_p_solve(6/6, k=6) == "easy"
    assert bucket_for_p_solve(4/6, k=6) == "medium_hard"
    assert bucket_for_p_solve(2/6, k=6) == "medium_hard"
    assert bucket_for_p_solve(1/6, k=6) == "medium_hard"
    assert bucket_for_p_solve(0/6, k=6) == "unsolved"


def test_easy_bucket_picks_shortest_verified_correct_trace():
    rollouts = [
        {"ok": True, "text": "correct but long " + ("x " * 200), "n_tokens": 220},
        {"ok": True, "text": "correct short", "n_tokens": 20},
        {"ok": True, "text": "correct medium " + ("x " * 60), "n_tokens": 70},
        {"ok": False, "text": "wrong tiny", "n_tokens": 5},
        {"ok": True, "text": "correct very long " + ("x " * 400), "n_tokens": 420},
        {"ok": True, "text": "correct mid2 " + ("x " * 90), "n_tokens": 100},
    ]
    sel = select_trace_for_bucket(rollouts, "easy")
    assert sel is not None
    assert sel["n_tokens"] == 20
    assert sel["text"] == "correct short"


def test_medium_hard_bucket_picks_median_not_shortest_or_truncated():
    # 2/6 correct -> medium_hard; correct traces have lengths 20, 120, 300 (but only 2 correct here)
    # Build exactly 2 correct out of 6.
    rollouts = [
        {"ok": True, "text": "short correct", "n_tokens": 20},
        {"ok": False, "text": "<think>partial...", "n_tokens": 10, "truncation_reason": "max_tokens"},  # truncated wrong
        {"ok": False, "text": "wrong", "n_tokens": 15},
        {"ok": True, "text": "long correct " + ("y " * 200), "n_tokens": 220},
        {"ok": False, "text": "wrong2", "n_tokens": 12},
        {"ok": False, "text": "wrong3", "n_tokens": 18},
    ]
    rec = synthetic_rollouts_for_question(
        question="q", answer="A", subject="chemistry", correct_count=2, k=6, seed=7
    )
    # use the synthetic record's selected trace (policy exercised)
    assert rec["bucket"] == "medium_hard"
    sel = rec["selected_trace"]
    assert sel is not None
    correct = [r for r in rec["rollouts"] if r["ok"]]
    lens = sorted(int(r["n_tokens"]) for r in correct)
    # median for 2 elements: our policy picks upper-middle (index 1)
    assert int(sel["n_tokens"]) == lens[len(lens)//2]
    # must NOT pick the shortest correct trace when there is a longer one
    assert int(sel["n_tokens"]) != min(lens)
    # and must not be a truncated wrong trace
    assert sel.get("truncation_reason") is None
    assert sel["ok"] is True


def test_unsolved_bucket_uses_reference_or_skips_cleanly():
    rollouts = [{"ok": False, "text": "wrong", "n_tokens": 10} for _ in range(6)]
    # no reference -> skip
    assert select_trace_for_bucket(rollouts, "unsolved", reference_trace=None) is None
    # with reference -> keep anchored reference
    sel = select_trace_for_bucket(rollouts, "unsolved", reference_trace="textbook grounded answer")
    assert sel is not None
    assert sel["source"] == "textbook_reference"
    assert sel["ok"] is True
    assert "textbook grounded answer" in sel["text"]


def test_pack_sequences_false_enforced_in_dataset():
    records = [
        synthetic_rollouts_for_question(question="q1", answer="A", subject="chemistry", correct_count=5, k=6, seed=1),
        synthetic_rollouts_for_question(question="q2", answer="B", subject="chemistry", correct_count=2, k=6, seed=2),
        synthetic_rollouts_for_question(question="q3", answer="C", subject="chemistry", correct_count=0, k=6, seed=3),
    ]
    ds = build_training_dataset(records, mode="sft")
    assert ds["pack_sequences"] is False
    assert all(ex["pack_sequences"] is False for ex in ds["examples"])

    ds2 = build_training_dataset(records, mode="orpo", lambda_nll=0.6)
    assert ds2["pack_sequences"] is False
    assert all(ex["pack_sequences"] is False for ex in ds2["examples"])
    assert ds2["lambda_nll"] >= 0.5

    # explicit enforcement rejects True
    bad = dict(ds)
    bad["pack_sequences"] = True
    try:
        enforce_pack_sequences_false(bad)
        assert False, "expected ValueError"
    except ValueError as e:
        assert "pack_sequences" in str(e)


def test_harmonic_mean_speedup_x_uses_wall_clock_not_tok_s():
    # Per-question wall-clock speedups are 2.0 and 2.0 => harmonic mean 2.0.
    # Tok/s ratios would be 4.0 and 1.0 => harmonic mean 1.6 (WRONG metric).
    base_rows = [
        {"ok": True, "pred": "A", "gold": "A", "elapsed_s": 10.0, "n_tokens": 100, "truncated": False, "think_chopped": False, "box_fallback": False},
        {"ok": False, "pred": "B", "gold": "A", "elapsed_s": 20.0, "n_tokens": 200, "truncated": False, "think_chopped": False, "box_fallback": False},
    ]
    lora_rows = [
        {"ok": True, "pred": "A", "gold": "A", "elapsed_s": 5.0, "n_tokens": 200, "truncated": False, "think_chopped": False, "box_fallback": False},
        {"ok": True, "pred": "A", "gold": "A", "elapsed_s": 10.0, "n_tokens": 100, "truncated": False, "think_chopped": False, "box_fallback": False},
    ]
    report = compute_paired_report(
        subject="math",
        base_rows=base_rows,
        lora_rows=lora_rows,
        base_elapsed_s=30.0,
        lora_elapsed_s=15.0,
        base_total_tokens=300,
        lora_total_tokens=300,
        n_requested=2,
        protocol={"model_id": "test"},
    )
    hs = report["delta"]["harmonic_mean_speedup_x"]
    # wall-clock per-question speedups: 10/5=2.0, 20/10=2.0
    assert abs(hs - 2.0) < 1e-6, f"expected wall-clock harmonic speedup 2.0, got {hs}"
    # ensure it's not the tok/s ratio harmonic mean (1.6)
    tok_s_ratios = [(200 / 5) / (100 / 10), (100 / 10) / (200 / 20)]  # 4.0, 1.0
    bad = harmonic_mean(tok_s_ratios)
    assert abs(bad - 1.6) < 1e-6
    assert abs(hs - bad) > 0.3


def test_harmonic_mean_speedup_x_falls_back_to_wall_speedup():
    # No per-question elapsed_s -> fallback to aggregate wall speedup.
    base_rows = [{"ok": True, "pred": "A", "gold": "A", "n_tokens": 100, "truncated": False, "think_chopped": False, "box_fallback": False}]
    lora_rows = [{"ok": True, "pred": "A", "gold": "A", "n_tokens": 50, "truncated": False, "think_chopped": False, "box_fallback": False}]
    report = compute_paired_report(
        subject="math",
        base_rows=base_rows,
        lora_rows=lora_rows,
        base_elapsed_s=10.0,
        lora_elapsed_s=4.0,
        base_total_tokens=100,
        lora_total_tokens=50,
        n_requested=1,
        protocol={"model_id": "test"},
    )
    assert abs(report["delta"]["harmonic_mean_speedup_x"] - 2.5) < 1e-6
    assert abs(report["delta"]["wall_speedup_x"] - 2.5) < 1e-6


def test_apply_nll_anchor_weight_scales_loss_and_grads():
    loss = 2.0
    grads = {"w1": 3.0, "nested": [1.0, -2.0], "t": (0.5, 1.5)}
    scaled_loss, scaled_grads = apply_nll_anchor_weight(loss, grads, 2.5)
    assert abs(scaled_loss - 5.0) < 1e-9
    assert abs(scaled_grads["w1"] - 7.5) < 1e-9
    assert abs(scaled_grads["nested"][0] - 2.5) < 1e-9
    assert abs(scaled_grads["nested"][1] - (-5.0)) < 1e-9
    assert abs(scaled_grads["t"][0] - 1.25) < 1e-9
    assert abs(scaled_grads["t"][1] - 3.75) < 1e-9

    # weight 1.0 is identity (no copy required)
    same_loss, same_grads = apply_nll_anchor_weight(loss, grads, 1.0)
    assert same_loss == 2.0
    assert same_grads is grads


def test_unsolved_examples_carry_nll_anchor_weight_in_dataset():
    records = [
        synthetic_rollouts_for_question(question="q1", answer="A", subject="chemistry", correct_count=0, k=6, seed=11),
        synthetic_rollouts_for_question(question="q2", answer="B", subject="chemistry", correct_count=5, k=6, seed=12),
    ]
    ds = build_training_dataset(records, mode="sft", unsolved_nll_anchor_weight=3.0)
    unsolved = [ex for ex in ds["examples"] if ex["bucket"] == "unsolved"]
    easy = [ex for ex in ds["examples"] if ex["bucket"] == "easy"]
    assert unsolved and easy
    assert all(float(ex["nll_anchor_weight"]) == 3.0 for ex in unsolved)
    # non-unsolved default anchor weight remains 1.0
    assert all(float(ex["nll_anchor_weight"]) == 1.0 for ex in easy)
