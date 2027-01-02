"""CPU-only tests for W403: exact McNemar, Wilson CI, difficulty bucketing, pack_sequences=False."""
from __future__ import annotations

import math
import sys
from pathlib import Path

# Ensure repo root is importable when running pytest from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_uncapped_paired_eval import exact_mcnemar_pvalue, wilson_ci, contingency_from_rows
from tools.train_difficulty_aware_lora import (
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
