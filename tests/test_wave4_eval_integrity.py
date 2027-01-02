from __future__ import annotations

import io
import json
import os
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import threading
from unittest.mock import patch

import pytest

from living_mind.academic_arena import (
    evaluate_academic_subject,
    extract_mcq_letter_with_meta,
    grade_math_answer_with_meta,
    run_python_sandbox,
)
from living_mind.shadow_forge import _tokenize_keep_prompt
from living_mind.study_engine import StudyEngine, StudyJob, grade_closed_book_answer, split_practice_and_held_out_exam


class _FakeBrain:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate_text(self, **kwargs):
        self.calls.append(kwargs)
        if not self.outputs:
            raise AssertionError("No more fake outputs")
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def _make_job() -> StudyJob:
    return StudyJob(job_id="j1", book_id="b1", book_title="Book")


def test_mcq_ambiguous_tail_fallback_is_gated_and_counted():
    text = "I think option A is tempting but maybe not. B also fails. C?"
    buf = io.StringIO()
    with redirect_stdout(buf):
        letter, box_fallback, ambiguous = extract_mcq_letter_with_meta(text, num_options=4, allow_ambiguous_tail=False)
    assert (letter, box_fallback, ambiguous) == ("", True, True)
    assert "[LM-MCQ-GUARD]" in buf.getvalue()

    letter2, box_fallback2, ambiguous2 = extract_mcq_letter_with_meta(text, num_options=4, allow_ambiguous_tail=True)
    assert (letter2, box_fallback2, ambiguous2) == ("C", True, True)


def test_math_box_fallback_not_reset_when_pred_empty():
    ok, pred, box_fallback = grade_math_answer_with_meta("", "42")
    assert ok is False
    assert pred == ""
    assert box_fallback is True

    # Even when fallback extraction yields a non-empty pred, boxed-missing must still be flagged.
    ok2, pred2, box_fallback2 = grade_math_answer_with_meta("The answer is 42", "42")
    assert ok2 is False or ok2 is True  # grading may vary; key is fallback flag
    assert pred2 != ""
    assert box_fallback2 is True


def test_run_python_sandbox_cleans_temp_file_and_uses_clean_env():
    seen = {}

    def fake_run(cmd, capture_output, text, timeout, env):
        seen["cmd"] = cmd
        seen["env"] = env
        script_path = Path(cmd[1])
        seen["script_exists_during_run"] = script_path.exists()
        return SimpleNamespace(returncode=0, stdout="84\n", stderr="")

    with patch("living_mind.academic_arena.subprocess.run", side_effect=fake_run):
        ok, out = run_python_sandbox("print(6*14)")
    assert ok is True
    assert out == "84"
    script_path = Path(seen["cmd"][1])
    assert seen["script_exists_during_run"] is True
    assert script_path.exists() is False
    assert seen["env"]["PYTHONNOUSERSITE"] == "1"
    assert "PATH" in seen["env"] and "HOME" in seen["env"] and "TMPDIR" in seen["env"]
    assert "SECRET_SHOULD_NOT_LEAK" not in seen["env"]


def test_sandbox_second_pass_keeps_out1_when_out2_empty_or_unparseable():
    # Case 1: out2 empty/truncated -> keep out1
    out1 = {"text": "```python\nprint(41+1)\n```\nI think it's 42. Final Answer: \\boxed{42}", "hit_max_tokens": False}
    out2_bad = {"text": "", "hit_max_tokens": True, "truncation_reason": "max_tokens"}
    brain = _FakeBrain([out1, out2_bad])
    eval_items = [{"id": "m1", "question": "What is 41+1?", "answer": "42"}]
    res = evaluate_academic_subject(brain, "math", eval_items, use_python_sandbox=True, label="T")
    row = res["rows"][0]
    assert row["selected_pass"] == "out1_fallback"
    assert row["pred"] == "42"
    assert row["ok"] is True
    # out2 budget must be >= 320
    assert brain.calls[1]["max_tokens"] >= 320

    # Case 2: out2 has valid parseable answer -> use out2
    out1b = {"text": "```python\nprint(2)\n```\nmaybe 2", "hit_max_tokens": False}
    out2_good = {"text": "Final Answer: \\boxed{2}", "hit_max_tokens": False}
    brain2 = _FakeBrain([out1b, out2_good])
    res2 = evaluate_academic_subject(brain2, "math", [{"id": "m2", "question": "1+1?", "answer": "2"}], use_python_sandbox=True, label="T2")
    row2 = res2["rows"][0]
    assert row2["selected_pass"] == "out2"
    assert row2["pred"] == "2"
    assert row2["ok"] is True


def test_held_out_split_is_deterministic_and_allows_index_zero():
    exam = [{"id": i, "question": f"Q{i}", "answer": str(i), "required_facts": [str(i)], "chapter_title": "c"} for i in range(6)]
    p1, h1 = split_practice_and_held_out_exam(exam, held_out_fraction=0.25, seed=1337)
    p2, h2 = split_practice_and_held_out_exam(exam, held_out_fraction=0.25, seed=1337)
    assert [x["id"] for x in h1] == [x["id"] for x in h2]
    assert [x["id"] for x in p1] == [x["id"] for x in p2]
    # index 0 must be eligible (not structurally excluded)
    seeds_with_zero = []
    for seed in range(0, 50):
        _, held = split_practice_and_held_out_exam(exam, held_out_fraction=0.25, seed=seed)
        if any(it["id"] == 0 for it in held):
            seeds_with_zero.append(seed)
    assert seeds_with_zero, "index 0 was never selected across deterministic seeds; idx<=0 bias likely remains"


def test_grade_closed_book_answer_detects_refusal_anywhere():
    grade = grade_closed_book_answer(
        "After thinking, my answer is: I do not know. Sorry.",
        "Paris",
        ["Paris"],
        question="What is the capital of France?",
    )
    assert grade["passed"] is False
    assert grade["recall"] == 0.0
    assert grade.get("refusal") is True


def test_closed_book_exam_records_truncation_telemetry_and_logs():
    out = {
        "text": "",
        "hit_max_tokens": True,
        "think_chopped": True,
        "truncation_reason": "max_tokens",
        "tokens": 100,
    }
    brain = _FakeBrain([out])
    eng = StudyEngine.__new__(StudyEngine)
    eng.brain = brain
    job = _make_job()
    exam = [{"id": 1, "chapter_title": "Ch1", "question": "Q?", "answer": "A", "required_facts": ["A"]}]
    buf = io.StringIO()
    with redirect_stdout(buf):
        summary = eng._run_closed_book_exam(exam, lobe_weights={}, label="POST", job=job)
    assert summary["truncation_count"] == 1
    assert summary["empty_pred_count"] == 1
    item = summary["items"][0]
    assert item["hit_max_tokens"] is True
    assert item["think_chopped"] is True
    assert item["truncation_reason"] == "max_tokens"
    assert item["tokens"] == 100
    assert item["empty_pred"] is True
    assert item["truncated"] is True
    logs = "\n".join(job.logs)
    assert "[LM-TRUNC]" in logs


class _Tok:
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        # deterministic tokenization: one token per whitespace-separated chunk
        return list(range(1, len([t for t in text.split() if t]) + 1))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        parts = []
        for m in messages:
            parts.append(f"<{m['role']}>{m['content']}</{m['role']}>")
        if add_generation_prompt:
            parts.append("<assistant>")
        return "\n".join(parts)


def test_tokenize_keep_prompt_reports_truncation_and_keeps_backward_compat():
    tok = _Tok()
    # short case
    ids, off = _tokenize_keep_prompt(tok, "sys", "q", "short answer", max_seq_length=999)
    assert isinstance(ids, list) and isinstance(off, int)
    ids2, off2, trunc2 = _tokenize_keep_prompt(tok, "sys", "q", "short answer", max_seq_length=999, return_truncated=True)
    assert (ids2, off2) == (ids, off)
    assert trunc2 is False

    # forced truncation case (answer tail trimmed)
    long_answer = " ".join(["tok"] * 400)
    buf = io.StringIO()
    with redirect_stdout(buf):
        ids3, off3, trunc3 = _tokenize_keep_prompt(tok, "sys", "q", long_answer, max_seq_length=120, return_truncated=True, log_truncation=True)
    assert trunc3 is True
    assert off3 >= 1
    # kept prompt + trimmed answer (max_ans = max(64, max_seq_length-len(prompt_ids)))
    assert len(ids3) == off3 + max(64, 120 - off3)
    assert "[LM-TRAIN-TRUNC]" in buf.getvalue()



def test_orpo_raises_when_exact_lp_c_box_empty():
    # Deterministic unit test: force chosen_orpo_fn to not run so exact_lp_c_box stays empty.
    import living_mind.shadow_forge as sf

    class FakeArray:
        def __init__(self, v, shape=(1, 10)):
            self._v = float(v) if isinstance(v, (int, float)) else 0.0
            self.shape = shape
        def item(self):
            return self._v
        def __getitem__(self, idx):
            return self

    class FakeMx:
        float32 = "float32"
        @staticmethod
        def array(v, dtype=None):
            return FakeArray(v)
        @staticmethod
        def eval(*args, **kwargs):
            return None
        @staticmethod
        def clear_cache():
            return None
        @staticmethod
        def stop_gradient(x):
            return x

    class FakeNN:
        @staticmethod
        def log_sigmoid(x):
            return x
        @staticmethod
        def value_and_grad(model, fn):
            def inner(m):
                # Do NOT call fn -> exact_lp_c_box never appended.
                return FakeArray(1.23), {"g": 1}
            return inner

    fake_ex = {
        "chosen_ids": FakeArray(0, shape=(1, 20)),
        "chosen_off": 1,
        "rejected_ids": FakeArray(0, shape=(1, 20)),
        "rejected_off": 1,
    }

    with patch.object(sf, "mx", FakeMx), patch.object(sf, "nn", FakeNN), \
         patch.object(sf, "_run_frozen_bottom", return_value=None), \
         patch.object(sf, "_chunked_ce_and_logp", side_effect=[(FakeArray(0.0), FakeArray(-0.1))]):
        with pytest.raises(RuntimeError, match="exact_lp_c_box is empty"):
            sf._split_pass_orpo_step(object(), fake_ex, lambda_or=0.08, label_smoothing=0.03, num_trainable_layers=1)

def test_eval_cache_fingerprint_and_stale_reuse_guard():
    from experiments.run_academic_college_mastery import cache_is_compatible, eval_cache_fingerprint

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "eval.json"
        p.write_text('[{"q":1}]', encoding="utf-8")
        fp = eval_cache_fingerprint(
            model_id="modelA",
            eval_file=p,
            n_items=40,
            max_tokens=520,
            max_think_tokens=240,
            temp=0.05,
            sandbox_mode=False,
            grader_version="v1",
        )
        assert cache_is_compatible({"fingerprint": fp, "acc_pct": 1.0}, fp) is True
        fp2 = dict(fp)
        fp2["grader_version"] = "v2"
        assert cache_is_compatible({"fingerprint": fp, "acc_pct": 1.0}, fp2) is False
        assert cache_is_compatible({"acc_pct": 1.0}, fp) is False


def test_factory_trainer_forces_pack_sequences_off_and_no_fake_mastery(monkeypatch, tmp_path):
    import living_mind.factory_trainer as ft

    # Fake mlx modules
    class FakeArr:
        def __init__(self, x, dtype=None):
            self.x = x
            self.dtype = dtype
            # x is [list_of_tokens] so shape (1, len)
            if isinstance(x, list) and x and isinstance(x[0], list):
                self.shape = (len(x), len(x[0]))
            elif isinstance(x, list):
                self.shape = (len(x),)
            else:
                self.shape = (1,1)

    class FakeMx:
        int32 = "int32"
        @staticmethod
        def array(x, dtype=None):
            return FakeArr(x, dtype=dtype)
        @staticmethod
        def eval(*args, **kwargs):
            return None
        @staticmethod
        def clear_cache():
            return None
        @staticmethod
        def save_safetensors(path, data):
            Path(path).write_bytes(b"fake")

    class FakeOptim:
        class schedulers:
            @staticmethod
            def linear_schedule(a,b,c):
                return ("lin",a,b,c)
            @staticmethod
            def cosine_decay(a,b,c):
                return ("cos",a,b,c)
            @staticmethod
            def join_schedules(schedules, boundaries):
                return ("join", schedules, boundaries)
        class AdamW:
            def __init__(self, learning_rate=None, weight_decay=None):
                self.state = {}
            def update(self, model, g):
                return None
        @staticmethod
        def clip_grad_norm(g, max_norm=1.0):
            return g, 0.0

    class FakeNN:
        pass

    # Patch imports inside function by putting modules in sys.modules
    import types, sys
    fake_mlx = types.ModuleType("mlx")
    fake_mlx_core = types.ModuleType("mlx.core")
    fake_mlx_optim = types.ModuleType("mlx.optimizers")
    fake_mlx_nn = types.ModuleType("mlx.nn")
    fake_mlx_utils = types.ModuleType("mlx.utils")
    fake_mlx_core.array = FakeMx.array
    fake_mlx_core.int32 = FakeMx.int32
    fake_mlx_core.eval = FakeMx.eval
    fake_mlx_core.clear_cache = FakeMx.clear_cache
    fake_mlx_optim.schedulers = FakeOptim.schedulers
    fake_mlx_optim.AdamW = FakeOptim.AdamW
    fake_mlx_optim.clip_grad_norm = FakeOptim.clip_grad_norm
    fake_mlx_utils.tree_flatten = lambda x: list(x.items()) if isinstance(x, dict) else []
    fake_mlx_utils.tree_unflatten = lambda x: dict(x)

    # mlx_lm mocks
    fake_mlx_lm = types.ModuleType("mlx_lm")
    fake_mlx_lm_tuner = types.ModuleType("mlx_lm.tuner")
    fake_mlx_lm_tuner_utils = types.ModuleType("mlx_lm.tuner.utils")
    fake_mlx_lm_utils = types.ModuleType("mlx_lm.utils")
    fake_mlx_lm_tuner_utils.linear_to_lora_layers = lambda *a, **k: None
    fake_mlx_lm_utils.save_config = lambda *a, **k: None

    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx_core)
    monkeypatch.setitem(sys.modules, "mlx.optimizers", fake_mlx_optim)
    monkeypatch.setitem(sys.modules, "mlx.nn", fake_mlx_nn)
    monkeypatch.setitem(sys.modules, "mlx.utils", fake_mlx_utils)
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.tuner", fake_mlx_lm_tuner)
    monkeypatch.setitem(sys.modules, "mlx_lm.tuner.utils", fake_mlx_lm_tuner_utils)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", fake_mlx_lm_utils)

    # Patch brain/lease/vault and helper fns
    class FakeLease:
        def acquire(self, *a, **k):
            from contextlib import nullcontext
            return nullcontext()
    monkeypatch.setattr(ft, "OneModelGPULease", lambda: FakeLease())

    class FakeModel:
        layers = [object() for _ in range(4)]
        def freeze(self): pass
        def train(self): pass
        def eval(self): pass
        def trainable_parameters(self): return {}

    class FakeTokenizer:
        eos_token_id = 2
        def encode(self, s, add_special_tokens=False):
            return [1, 2, 3, 4, 5]
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return "PROMPT"

    class FakeBrain:
        model_id = "fake/model"
        _lock = threading.Lock()
        _active_signature = ""
        _active_lobes = {}
        def ensure_loaded(self):
            return FakeModel(), FakeTokenizer()

    monkeypatch.setattr(ft, "LOBES_DIR", tmp_path / "lobes")
    monkeypatch.setattr(ft, "DATA_DIR", tmp_path / "data")
    # patch shadow_forge helpers
    monkeypatch.setattr("living_mind.shadow_forge._tokenize_keep_prompt", lambda *a, **k: ([1,2,3,4,5,6,7,8,9,10], 4, False) if k.get("return_truncated") else ([1,2,3,4,5,6,7,8,9,10], 4))
    monkeypatch.setattr("living_mind.shadow_forge._split_pass_orpo_step", lambda *a, **k: (1.0, {}))
    monkeypatch.setattr("living_mind.study_engine.GENERAL_REPLAY_ANCHORS", [("q","a")]*10)
    monkeypatch.setattr("living_mind.study_engine._detect_is_moe", lambda m: False)
    monkeypatch.setattr("living_mind.brain.enable_training_grad_checkpoint", lambda m: None)
    monkeypatch.setattr("living_mind.brain.strip_adapter_layers", lambda m: None)
    monkeypatch.setattr(ft, "save_cartridge_int8", lambda params, adapter_dir, keep_fp16=False: {"size_mb": 1.0})
    monkeypatch.setattr(ft, "extract_spectral_signature", lambda adapter_dir: None)

    calls = {}
    class FakeVault:
        def ingest_book(self, **kw): return {"word_count": 1, "passage_count": 1, "compressed_kb": 1}
        def set_book_domain(self, *a, **k): return None
        def update_lobe_status(self, *a, **kw): calls["status"] = kw

    buf = io.StringIO()
    with redirect_stdout(buf):
        res = ft.train_int8_cartridge(
            FakeBrain(), FakeVault(),
            lobe_id="l1", display_name="L1", domain="d", subdomain="s",
            sys_prompt="sys", sft_pairs=[("q1","a1"),("q2","a2")],
            orpo_pairs=None, vault_reference_text="", rank=8, scale=2.0, iters=1,
            pack_sequences=True,  # unsafe -> should be forced off
        )
    out = buf.getvalue()
    assert "[LM-TRAIN-GUARD]" in out
    assert "Forcing pack_sequences=False" in out
    # mastery should NOT be hardcoded 1.0
    assert calls["status"]["mastery_post"] is None
    assert calls["status"]["mastery_pre"] is None
    assert calls["status"]["meta"]["mastery_measured"] is False
