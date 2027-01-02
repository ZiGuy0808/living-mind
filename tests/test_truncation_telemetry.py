"""CPU-only tests for Wave3 W304 truncation telemetry and confound detection (0.0 GB GPU).

Covers:
1. brain.generate_text() structured telemetry fields for clean, max_tokens, max_think_tokens chop,
   near-cap close, and unclosed-think outputs.
2. Crisp [LM-TRUNC] warning printed whenever any truncation flag triggers.
3. academic_arena evaluate_academic_subject() persists empty_pred_count/rate, truncated_count,
   think_chopped_count, cond_acc_pct, box_fallback flags, and [CONFOUND WARNING].
4. Missing \\boxed{} fallback is explicitly flagged via box_fallback=True.
"""
from __future__ import annotations

import threading

import mlx.core as mx
import pytest

# Strictly CPU-only: never allocate Metal/GPU memory for tensor ops in these unit tests.
mx.set_default_device(mx.cpu)

from living_mind import academic_arena as arena_mod
from living_mind import brain as brain_mod
from living_mind.academic_arena import (
    evaluate_academic_subject,
    grade_math_answer_with_meta,
)
from living_mind.brain import LivingBrain

# Build think-tag literals from codepoints so markdown/tool transports never mangle them.
THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)


class FakeTokenizer:
    def __init__(self) -> None:
        self.encode_calls: list[str] = []

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        **kwargs,
    ) -> str:
        return "PROMPT::" + "|".join(str(m.get("content", "")) for m in messages)

    def encode(self, text: str) -> list[str]:
        self.encode_calls.append(str(text))
        return str(text).split()


class FakeModel:
    def __init__(self) -> None:
        self.layers: list = []

    def eval(self):
        return self


def _make_generate_brain() -> LivingBrain:
    br = object.__new__(LivingBrain)
    br.model_id = "fake-model"
    br.model = FakeModel()
    br.tokenizer = FakeTokenizer()
    br._lock = threading.RLock()
    br._load_time_s = 0.0
    br._active_signature = "base"
    br._active_lobes = {}
    br.ensure_loaded = lambda: (br.model, br.tokenizer)
    br.activate_lobes = lambda *a, **k: {"swap_ms": 0.1, "active_lobes": {}, "cache_hit": True}
    br.active_architecture_xray = lambda: {"model_id": "fake-model"}
    return br


def _patch_generate(monkeypatch, generate_fn) -> None:
    monkeypatch.setattr(brain_mod, "make_sampler", lambda **k: object())
    monkeypatch.setattr(brain_mod, "make_logits_processors", lambda **k: [])
    monkeypatch.setattr(brain_mod, "generate", generate_fn)


# ─── 1. brain.generate_text telemetry flags ────────────────────────────────

def test_generate_text_clean_output_flags_and_no_warning(monkeypatch, capsys):
    def fake_generate(model, tokenizer, *, prompt, max_tokens, sampler, logits_processors, verbose=False):
        return "short clean answer"

    _patch_generate(monkeypatch, fake_generate)
    br = _make_generate_brain()
    res = br.generate_text(
        [{"role": "user", "content": "hi"}],
        enable_thinking=False,
        max_tokens=64,
    )
    assert res["text"] == "short clean answer"
    # Existing return keys stay backwards-compatible.
    for key in ("text", "elapsed_s", "tokens", "tok_per_s", "swap_info", "xray"):
        assert key in res
    assert res["hit_max_tokens"] is False
    assert res["think_chopped"] is False
    assert res["think_closed_near_cap"] is False
    assert res["unclosed_think"] is False
    assert res["truncation_reason"] is None
    assert "[LM-TRUNC]" not in capsys.readouterr().out


def test_generate_text_hit_max_tokens_flag_and_warning(monkeypatch, capsys):
    def fake_generate(model, tokenizer, *, prompt, max_tokens, sampler, logits_processors, verbose=False):
        return " ".join(["w"] * max_tokens)

    _patch_generate(monkeypatch, fake_generate)
    br = _make_generate_brain()
    res = br.generate_text(
        [{"role": "user", "content": "write a lot"}],
        enable_thinking=False,
        max_tokens=12,
    )
    assert res["hit_max_tokens"] is True
    assert res["think_chopped"] is False
    assert res["think_closed_near_cap"] is False
    assert res["unclosed_think"] is False
    assert res["truncation_reason"] == "max_tokens"
    out = capsys.readouterr().out
    assert "[LM-TRUNC]" in out
    assert "reason=max_tokens" in out
    assert "hit_max_tokens=True" in out


def test_generate_text_think_chopped_flag_and_warning(monkeypatch, capsys):
    calls: list[dict] = []

    def fake_generate(model, tokenizer, *, prompt, max_tokens, sampler, logits_processors, verbose=False):
        calls.append({"prompt": prompt, "max_tokens": max_tokens})
        if len(calls) == 1:
            return f"{THINK_OPEN}still reasoning without closing"
        return "Final Answer: \\boxed{B}"

    _patch_generate(monkeypatch, fake_generate)
    br = _make_generate_brain()
    res = br.generate_text(
        [{"role": "user", "content": "q"}],
        enable_thinking=True,
        strip_thinking=True,
        max_tokens=120,
        max_think_tokens=20,
    )
    assert len(calls) == 2
    assert res["think_chopped"] is True
    assert res["hit_max_tokens"] is False
    assert res["think_closed_near_cap"] is False
    assert res["unclosed_think"] is False
    assert res["truncation_reason"] == "max_think_chop"
    assert res["text"] == "Final Answer: \\boxed{B}"
    out = capsys.readouterr().out
    assert "[LM-TRUNC]" in out
    assert "reason=max_think_chop" in out
    assert "think_chopped=True" in out


def test_generate_text_think_closed_near_cap_flag_and_warning(monkeypatch, capsys):
    calls: list[dict] = []
    # 9 tokens in part1, >= 80% of max_think_tokens=10, with explicit think close.
    part1 = f"{THINK_OPEN}a b c d e f g h{THINK_CLOSE} partial"

    def fake_generate(model, tokenizer, *, prompt, max_tokens, sampler, logits_processors, verbose=False):
        calls.append({"prompt": prompt, "max_tokens": max_tokens})
        return part1 if len(calls) == 1 else "done"

    _patch_generate(monkeypatch, fake_generate)
    br = _make_generate_brain()
    res = br.generate_text(
        [{"role": "user", "content": "q"}],
        enable_thinking=True,
        strip_thinking=True,
        max_tokens=150,
        max_think_tokens=10,
    )
    assert len(calls) == 2
    assert res["think_closed_near_cap"] is True
    assert res["think_chopped"] is False
    assert res["hit_max_tokens"] is False
    assert res["unclosed_think"] is False
    assert res["truncation_reason"] is None
    out = capsys.readouterr().out
    assert "[LM-TRUNC]" in out
    assert "think_closed_near_cap=True" in out


def test_generate_text_unclosed_think_flag_and_warning(monkeypatch, capsys):
    def fake_generate(model, tokenizer, *, prompt, max_tokens, sampler, logits_processors, verbose=False):
        return f"{THINK_OPEN}never closed but short"

    _patch_generate(monkeypatch, fake_generate)
    br = _make_generate_brain()
    res = br.generate_text(
        [{"role": "user", "content": "q"}],
        enable_thinking=True,
        strip_thinking=True,
        max_tokens=100,
        max_think_tokens=None,
    )
    assert res["unclosed_think"] is True
    assert res["hit_max_tokens"] is False
    assert res["think_chopped"] is False
    assert res["truncation_reason"] == "unclosed_think"
    assert "never closed" not in res["text"]
    out = capsys.readouterr().out
    assert "[LM-TRUNC]" in out
    assert "reason=unclosed_think" in out
    assert "unclosed_think=True" in out


# ─── 2. academic_arena grading and confound telemetry ──────────────────────

class FakeEvalBrain:
    def __init__(self, outputs: list[dict]) -> None:
        self.outputs = list(outputs)
        self.calls = 0

    def generate_text(self, **kwargs):
        self.calls += 1
        return dict(self.outputs.pop(0))


def _gen_out(text: str, **flags) -> dict:
    base = {
        "text": text,
        "hit_max_tokens": False,
        "think_chopped": False,
        "think_closed_near_cap": False,
        "unclosed_think": False,
        "truncation_reason": None,
    }
    base.update(flags)
    return base


def _mcq_item(qid: str, answer: str) -> dict:
    return {
        "id": qid,
        "question": "Which option is correct?",
        "options": ["one", "two", "three", "four"],
        "answer": answer,
    }


def test_grade_math_answer_with_meta_flags_box_fallback():
    ok, pred, box_fallback = grade_math_answer_with_meta("Final Answer: \\boxed{42}", "42")
    assert (ok, pred, box_fallback) == (True, "42", False)

    ok2, pred2, box_fallback2 = grade_math_answer_with_meta("Final Answer: 42", "42")
    assert ok2 is True
    assert pred2 == "42"
    assert box_fallback2 is True

    ok3, pred3, box_fallback3 = grade_math_answer_with_meta("reasoning here\n42", "42")
    assert ok3 is True
    assert pred3 == "42"
    assert box_fallback3 is True


def test_evaluate_academic_subject_tracks_truncation_empty_and_cond_acc(monkeypatch, capsys):
    items = [_mcq_item("q1", "B"), _mcq_item("q2", "A"), _mcq_item("q3", "C")]
    brain = FakeEvalBrain(
        [
            # q1: truncated + think chopped, but answered correctly
            _gen_out(
                "Final Answer: \\boxed{B}",
                hit_max_tokens=True,
                think_chopped=True,
                truncation_reason="max_think_chop",
            ),
            # q2: empty prediction -> excluded from cond_acc_pct
            _gen_out(""),
            # q3: missing boxed, recovered via option regex fallback -> box_fallback=True
            _gen_out("Option C"),
        ]
    )
    res = evaluate_academic_subject(brain, "biology", items, label="TEST-LORA")

    assert res["total"] == 3
    assert res["correct"] == 2
    assert res["acc_pct"] == pytest.approx(66.7, abs=0.1)
    assert res["cond_acc_pct"] == 100.0  # 2/2 strictly on non-empty answered items
    assert res["empty_pred_count"] == 1
    assert res["empty_pred_rate"] == pytest.approx(0.3333, abs=1e-4)
    assert res["truncated_count"] == 1
    assert res["think_chopped_count"] == 1
    assert res["box_fallback_count"] == 1
    assert res["confound_warning"] is True

    rows = res["rows"]
    assert rows[0]["truncated"] is True
    assert rows[0]["think_chopped"] is True
    assert rows[0]["truncation_reason"] == "max_think_chop"
    assert rows[0]["box_fallback"] is False
    assert rows[1]["pred"] == ""
    assert rows[1]["box_fallback"] is False
    assert rows[2]["box_fallback"] is True
    assert rows[2]["pred"] == "C"

    out = capsys.readouterr().out
    assert "[CONFOUND WARNING]" in out
    assert "empty_pred_rate=" in out
    assert "truncated=1/3" in out


def test_evaluate_academic_subject_warns_on_empty_rate_only(capsys):
    items = [_mcq_item("q1", "A"), _mcq_item("q2", "B")]
    brain = FakeEvalBrain([_gen_out(""), _gen_out("")])
    res = evaluate_academic_subject(brain, "chemistry", items, label="EMPTY-ONLY")
    assert res["empty_pred_count"] == 2
    assert res["empty_pred_rate"] == 1.0
    assert res["truncated_count"] == 0
    assert res["cond_acc_pct"] == 0.0
    assert res["confound_warning"] is True
    assert "[CONFOUND WARNING]" in capsys.readouterr().out


def test_evaluate_academic_subject_clean_no_warning_and_baseline_delta_warns(capsys):
    items = [
        {"id": "m1", "question": "2+2?", "options": [], "answer": "4"},
        {"id": "m2", "question": "3+3?", "options": [], "answer": "6"},
    ]
    clean_brain = FakeEvalBrain(
        [
            _gen_out("Final Answer: \\boxed{4}"),
            _gen_out("Final Answer: \\boxed{6}"),
        ]
    )
    clean = evaluate_academic_subject(clean_brain, "math", items, label="CLEAN-MATH")
    assert clean["correct"] == 2
    assert clean["cond_acc_pct"] == 100.0
    assert clean["empty_pred_count"] == 0
    assert clean["empty_pred_rate"] == 0.0
    assert clean["truncated_count"] == 0
    assert clean["think_chopped_count"] == 0
    assert clean["confound_warning"] is False
    assert "[CONFOUND WARNING]" not in capsys.readouterr().out

    # Same clean run, but compared against a base run with 1/2 truncated -> |base_trunc - lora_trunc| triggers warning.
    clean_brain2 = FakeEvalBrain(
        [
            _gen_out("Final Answer: \\boxed{4}"),
            _gen_out("Final Answer: \\boxed{6}"),
        ]
    )
    baseline = {"total": 2, "truncated_count": 1, "truncated_rate": 0.5}
    compared = evaluate_academic_subject(
        clean_brain2, "math", items, label="CLEAN-MATH-VS-BASE", baseline_result=baseline
    )
    assert compared["truncated_count"] == 0
    assert compared["confound_warning"] is True
    out = capsys.readouterr().out
    assert "[CONFOUND WARNING]" in out
    assert "|delta|=" in out
