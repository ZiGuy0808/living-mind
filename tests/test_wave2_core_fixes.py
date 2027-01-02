"""CPU-only tests for Track W201 core/critic fixes (0.0 GB GPU).

Covers:
1. brain.generate_text strip_thinking=True even when enable_thinking=True.
2. brain.generate_text continues remaining budget when </think> closed near max_think_tokens.
3. brain strict adapter key-match check raising RuntimeError on 0 matched keys.
4. study_engine full-book chapter/chunk coverage without silent 24-chapter / 3,400-char drops.
5. study_engine deterministic practice/held-out split + RLVR weak-spot exclusion.
6. cartridge_codec merge_cartridges_knots_ties_fast key-union over heterogeneous adapters.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import mlx.core as mx
import pytest

# Strictly CPU-only: never allocate Metal/GPU memory for tensor ops in these unit tests.
mx.set_default_device(mx.cpu)

# Build think-tag literals from codepoints so markdown/tool transports never mangle them.
THINK_OPEN = chr(60) + "think" + chr(62)
THINK_CLOSE = chr(60) + "/think" + chr(62)

from living_mind import brain as brain_mod
from living_mind import cartridge_codec as codec_mod
from living_mind import study_engine as study_mod
from living_mind.brain import LivingBrain, _load_adapter_weights_strict
from living_mind.config import StudyConfig
from living_mind.study_engine import (
    StudyEngine,
    StudyJob,
    _chunk_text,
    split_practice_and_held_out_exam,
)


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


class FakeParamModel:
    def __init__(self, param_keys: list[str]) -> None:
        self.layers: list = []
        self._params = {k: mx.array(0.0) for k in param_keys}
        self.loaded_weights = None

    def named_modules(self):
        return []

    def parameters(self):
        return self._params

    def eval(self):
        return self

    def load_weights(self, weights, strict: bool = False):
        self.loaded_weights = list(weights)


def _make_generate_brain(model=None) -> LivingBrain:
    br = object.__new__(LivingBrain)
    br.model_id = "fake-model"
    br.model = model or FakeParamModel([])
    br.tokenizer = FakeTokenizer()
    br._lock = threading.RLock()
    br._load_time_s = 0.0
    br._active_signature = "base"
    br._active_lobes = {}
    br.ensure_loaded = lambda: (br.model, br.tokenizer)
    br.activate_lobes = lambda *a, **k: {"swap_ms": 0.1, "active_lobes": {}, "cache_hit": True}
    return br


def _patch_generate(monkeypatch, generate_fn) -> None:
    monkeypatch.setattr(brain_mod, "make_sampler", lambda **k: object())
    monkeypatch.setattr(brain_mod, "make_logits_processors", lambda **k: [])
    monkeypatch.setattr(brain_mod, "generate", generate_fn)


# ─── 1. strip_thinking=True must strip even when enable_thinking=True ────────

def test_strip_thinking_true_always_strips_even_when_thinking_enabled(monkeypatch):
    def fake_generate(model, tokenizer, *, prompt, max_tokens, sampler, logits_processors, verbose=False):
        return f"{THINK_OPEN}secret internal plan{THINK_CLOSE}The final answer is 42."

    _patch_generate(monkeypatch, fake_generate)
    br = _make_generate_brain()
    res = br.generate_text(
        [{"role": "user", "content": "What is 6*7?"}],
        enable_thinking=True,
        strip_thinking=True,
        max_tokens=64,
    )
    assert res["text"] == "The final answer is 42."
    assert "secret" not in res["text"]
    assert "thinking" not in res["text"]


def test_strip_thinking_false_keeps_thinking_when_enabled(monkeypatch):
    def fake_generate(model, tokenizer, *, prompt, max_tokens, sampler, logits_processors, verbose=False):
        return f"{THINK_OPEN}visible plan{THINK_CLOSE}Answer."

    _patch_generate(monkeypatch, fake_generate)
    br = _make_generate_brain()
    res = br.generate_text(
        [{"role": "user", "content": "q"}],
        enable_thinking=True,
        strip_thinking=False,
        max_tokens=64,
    )
    assert "visible plan" in res["text"]


# ─── 2. </think> closed near max_think_tokens continues remaining budget ─────

def test_generate_text_continues_when_think_closed_near_cap(monkeypatch):
    calls: list[dict] = []
    part1 = f"{THINK_OPEN}t1 t2 t3 t4 t5 t6 {THINK_CLOSE}partial answer"
    part2 = " completed with the remaining budget."

    def fake_generate(model, tokenizer, *, prompt, max_tokens, sampler, logits_processors, verbose=False):
        calls.append({"prompt": prompt, "max_tokens": max_tokens})
        if len(calls) == 1:
            return part1
        return part2

    _patch_generate(monkeypatch, fake_generate)
    br = _make_generate_brain()
    res = br.generate_text(
        [{"role": "user", "content": "Explain clearly."}],
        enable_thinking=True,
        strip_thinking=True,
        max_tokens=80,
        max_think_tokens=10,
    )
    assert len(calls) == 2, "must continue generating instead of returning truncated part1"
    assert calls[1]["prompt"] == calls[0]["prompt"] + part1
    assert calls[1]["max_tokens"] == max(64, 80 - 10)
    assert "partial answer" in res["text"]
    assert "completed with the remaining budget." in res["text"]
    assert "</think>" not in res["text"]


def test_generate_text_continues_incomplete_tool_call_output(monkeypatch):
    calls: list[dict] = []
    part1 = '{"answer": 42'
    part2 = ', "done": true}'

    def fake_generate(model, tokenizer, *, prompt, max_tokens, sampler, logits_processors, verbose=False):
        calls.append({"prompt": prompt, "max_tokens": max_tokens})
        return part1 if len(calls) == 1 else part2

    _patch_generate(monkeypatch, fake_generate)
    br = _make_generate_brain()
    res = br.generate_text(
        [{"role": "user", "content": "call foo"}],
        enable_thinking=True,
        strip_thinking=True,
        max_tokens=200,
        max_think_tokens=100,
    )
    assert len(calls) == 2
    assert '"answer": 42' in res["text"] and '"done": true' in res["text"]


def test_generate_text_unclosed_think_still_forces_close(monkeypatch):
    calls: list[dict] = []

    def fake_generate(model, tokenizer, *, prompt, max_tokens, sampler, logits_processors, verbose=False):
        calls.append({"prompt": prompt, "max_tokens": max_tokens})
        return f"{THINK_OPEN}still thinking" if len(calls) == 1 else "final answer"

    _patch_generate(monkeypatch, fake_generate)
    br = _make_generate_brain()
    res = br.generate_text(
        [{"role": "user", "content": "q"}],
        enable_thinking=True,
        strip_thinking=True,
        max_tokens=100,
        max_think_tokens=20,
    )
    assert len(calls) == 2
    assert "final answer" in res["text"]
    assert "still thinking" not in res["text"] or res["text"].endswith("final answer")


# ─── 3. Strict adapter key-match check ──────────────────────────────────────

def test_strict_adapter_load_raises_on_zero_matched_keys_and_loads_on_match():
    model = FakeParamModel(["model.layers.0.self_attn.q_proj.lora_a"])
    bad = [("wrong.prefix.layers.0.self_attn.q_proj.lora_a", mx.array([1.0]))]
    with pytest.raises(RuntimeError) as exc:
        _load_adapter_weights_strict(model, bad, source="test adapter")
    msg = str(exc.value)
    assert "0/1 adapter tensor keys matched" in msg
    assert "prefix" in msg.lower()
    assert model.loaded_weights is None

    good = [("model.layers.0.self_attn.q_proj.lora_a", mx.array([1.0]))]
    matched = _load_adapter_weights_strict(model, good, source="test adapter")
    assert matched == 1
    assert model.loaded_weights == good


def test_activate_lobes_raises_clear_error_on_prefix_mismatch(tmp_path, monkeypatch):
    lobe_dir = tmp_path / "bad_lobe"
    adapter_dir = lobe_dir / "adapters"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_config.json").write_text(
        '{"num_layers": 1, "lora_parameters": {"rank": 1, "scale": 2.0}}', encoding="utf-8"
    )
    (adapter_dir / "adapters.int8.safetensors").write_bytes(b"")

    model = FakeParamModel(["model.layers.0.self_attn.q_proj.lora_a"])
    br = _make_generate_brain(model=model)
    del br.activate_lobes  # use the real LivingBrain.activate_lobes implementation
    monkeypatch.setattr(brain_mod, "LOBES_DIR", tmp_path)
    monkeypatch.setattr(brain_mod, "has_sealed_adapter", lambda p: True)
    monkeypatch.setattr(brain_mod, "strip_adapter_layers", lambda m: m)
    monkeypatch.setattr(brain_mod, "linear_to_lora_layers", lambda *a, **k: None)
    monkeypatch.setattr(
        brain_mod,
        "load_cartridge_tensors",
        lambda d, dtype=None: {"wrong.layers.0.self_attn.q_proj.lora_a": mx.array([1.0])},
    )
    with pytest.raises(RuntimeError, match="0/1 adapter tensor keys matched"):
        br.activate_lobes({"bad_lobe": 1.0})
    assert model.loaded_weights is None


# ─── 4. study_engine full-book coverage / clean chunking ────────────────────

class RecordingBrain:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate_text(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        return {"text": '[{"q": "What is the marker in Test Book?", "a": "The marker is exact."}]'}


def _engine_with_recording_brain():
    eng = object.__new__(StudyEngine)
    eng.brain = RecordingBrain()
    return eng


def _job() -> StudyJob:
    return StudyJob(job_id="j1", book_id="book1", book_title="Test Book")


def test_chunk_text_covers_entire_long_chapter_without_arbitrary_3400_cut():
    text = "START_FACT_ALPHA " + ("filler " * 900) + " TAIL_FACT_OMEGA"
    assert len(text) > 3400
    chunks = _chunk_text(text, 1200)
    assert len(chunks) >= 4
    assert all(len(c) <= 1200 for c in chunks)
    assert "START_FACT_ALPHA" in chunks[0]
    assert "TAIL_FACT_OMEGA" in chunks[-1]
    # Default (no explicit cap) keeps the full chapter intact.
    assert _chunk_text(text, None) == [text]


def test_seal_study_notes_default_covers_long_chapter_tail():
    eng = _engine_with_recording_brain()
    long_text = "START_FACT_ALPHA " + ("filler " * 900) + " TAIL_FACT_OMEGA"
    chapters = [{"chapter_idx": 0, "title": "Chapter One", "passages": [{"text": long_text}]}]
    cards = eng._generate_seal_study_notes("Test Book", chapters, _job())
    all_prompts = "\n".join(call["messages"][-1]["content"] for call in eng.brain.calls)
    assert "START_FACT_ALPHA" in all_prompts
    assert "TAIL_FACT_OMEGA" in all_prompts
    assert any("TAIL_FACT_OMEGA" in (card.get("context") or "") for card in cards)


def test_seal_study_notes_default_covers_all_chapters_over_24():
    eng = _engine_with_recording_brain()
    chapters = [
        {
            "chapter_idx": i,
            "title": f"Chapter {i + 1:02d} TITLE_{i + 1:02d}",
            "passages": [{"text": f"Unique fact FACT_{i + 1:02d} in chapter {i + 1}."}],
        }
        for i in range(30)
    ]
    cards = eng._generate_seal_study_notes("Test Book", chapters, _job())
    all_prompts = "\n".join(call["messages"][-1]["content"] for call in eng.brain.calls)
    all_contexts = "\n".join((c.get("context") or "") for c in cards)
    for i in range(30):
        marker = f"FACT_{i + 1:02d}"
        assert marker in all_prompts, f"chapter {i + 1} missing from generation prompts"
        assert marker in all_contexts, f"chapter {i + 1} missing from study card contexts"


def test_seal_study_notes_explicit_max_chapters_and_chunk_size():
    eng = _engine_with_recording_brain()
    chapters = [
        {
            "chapter_idx": i,
            "title": f"Ch{i}",
            "passages": [{"text": ("A" * 1200) + f" CHUNK_TAIL_{i}"}],
        }
        for i in range(6)
    ]
    eng._generate_seal_study_notes(
        "Test Book",
        chapters,
        _job(),
        max_chapters=2,
        max_chars_per_chapter=500,
    )
    all_prompts = "\n".join(call["messages"][-1]["content"] for call in eng.brain.calls)
    # Deterministic even spacing of max_chapters=2 from 6 -> indices 0 and 3.
    assert "CHUNK_TAIL_0" in all_prompts
    assert "CHUNK_TAIL_3" in all_prompts
    assert "CHUNK_TAIL_1" not in all_prompts
    assert "CHUNK_TAIL_2" not in all_prompts


# ─── 5. Deterministic practice / held-out split + RLVR exclusion ────────────

def test_split_practice_and_held_out_is_deterministic_disjoint_and_complete():
    exam = [{"id": i, "question": f"q{i}", "answer": f"a{i}"} for i in range(1, 13)]
    p1, h1 = split_practice_and_held_out_exam(exam)
    p2, h2 = split_practice_and_held_out_exam(exam)
    p_ids = [x["id"] for x in p1]
    h_ids = [x["id"] for x in h1]
    assert p_ids == [x["id"] for x in p2]
    assert h_ids == [x["id"] for x in h2]
    assert set(p_ids).isdisjoint(set(h_ids))
    assert set(p_ids) | set(h_ids) == {x["id"] for x in exam}
    assert p_ids and h_ids
    assert h_ids == [4, 7, 10]


def test_targeted_weak_spot_notes_excludes_held_out_items():
    eng = _engine_with_recording_brain()
    exam = [
        {"id": i, "question": f"Question {i}?", "answer": f"Answer {i}.", "source_text": f"Source {i}."}
        for i in range(1, 5)
    ]
    exam_by_id = {e["id"]: e for e in exam}
    missed = [
        {"id": 1, "missed": ["Answer"], "question": exam[0]["question"], "model_answer": "wrong"},
        {"id": 3, "missed": ["Answer"], "question": exam[2]["question"], "model_answer": "wrong"},
    ]
    passed = [{"id": 2, "passed": True}, {"id": 4, "passed": True}]
    held_out_ids = {3}
    cards = eng._generate_targeted_weak_spot_notes(
        "Test Book", exam_by_id, missed, passed, _job(), held_out_ids=held_out_ids
    )
    card_qs = [c["q"] for c in cards]
    card_as = [c["a"] for c in cards]
    # Held-out Q3/A3 never appear as cards or in any generator prompt.
    assert exam[2]["question"] not in card_qs
    assert exam[2]["answer"] not in card_as
    assert exam[0]["question"] in card_qs
    assert exam[1]["question"] in card_qs  # passed practice item kept anchored
    assert exam[3]["question"] in card_qs
    all_prompts = "\n".join(call["messages"][-1]["content"] for call in eng.brain.calls)
    assert "Question 3?" not in all_prompts
    assert "Answer 3." not in all_prompts


def test_execute_seal_rlvr_never_drills_held_out_eval_items(tmp_path, monkeypatch):
    monkeypatch.setattr(study_mod, "LOBES_DIR", tmp_path)
    (tmp_path / "book1").mkdir(parents=True, exist_ok=True)

    exam = [
        {
            "id": i,
            "chapter_idx": 0,
            "chapter_title": "Ch1",
            "question": f"Question {i}?",
            "answer": f"Answer {i}.",
            "required_facts": [f"Answer {i}"],
            "source_text": f"Source {i}.",
        }
        for i in range(1, 9)
    ]
    practice_exam, held_out_eval = split_practice_and_held_out_exam(exam)
    held_out_ids = {e["id"] for e in held_out_eval}
    practice_ids = {e["id"] for e in practice_exam}
    assert held_out_ids and practice_ids
    assert held_out_ids.isdisjoint(practice_ids)

    recorded: dict = {}

    class FakeVault:
        def __init__(self) -> None:
            self.updates: list = []

        def update_lobe_status(self, *args, **kwargs):
            self.updates.append((args, kwargs))

        def get_chapters(self, book_id):
            return [{"chapter_idx": 0, "title": "Ch1", "passages": [{"text": "fact"}]}]

    class FakeBrain:
        def __init__(self) -> None:
            self.model_id = "fake"
            self._active_signature = "base"
            self._active_lobes = {}

        def reset_to_base(self):
            self._active_signature = "base"
            self._active_lobes = {}

    eng = object.__new__(StudyEngine)
    eng.vault = FakeVault()
    eng.brain = FakeBrain()
    eng._generate_exam_bank = lambda *a, **k: exam

    def fake_run_exam(sel_exam, lobe_weights, label, job):
        return {
            "label": label,
            "pass_rate": 0.0,
            "avg_recall": 0.0,
            "passed": 0,
            "total": len(sel_exam),
            "items": [
                {
                    "id": e["id"],
                    "passed": False,
                    "question": e["question"],
                    "expected": e["answer"],
                    "required_facts": e["required_facts"],
                    "model_answer": "wrong",
                    "recall": 0.0,
                    "matched": [],
                    "missed": e["required_facts"],
                }
                for e in sel_exam
            ],
        }

    eng._run_closed_book_exam = fake_run_exam
    eng._generate_seal_study_notes = lambda *a, **k: [
        {"q": "What is a fact in Test Book?", "a": "A fact.", "context": "fact", "is_replay": False}
    ]

    def fake_weak_spot(book_title, exam_by_id, missed, passed, job, *, held_out_ids=None):
        recorded["missed_ids"] = [m["id"] for m in missed]
        recorded["passed_ids"] = [p["id"] for p in passed]
        recorded["held_out_ids"] = set(held_out_ids or set())
        return [{"q": "Corrective card?", "a": "Corrective answer.", "context": "fact", "is_replay": False}]

    eng._generate_targeted_weak_spot_notes = fake_weak_spot
    eng._train_isolated_lobe_distill = lambda **kwargs: 0.0

    job = StudyJob(job_id="j1", book_id="book1", book_title="Test Book")
    eng._execute_seal_rlvr(job, StudyConfig(max_rl_rounds=1, mastery_target=0.99))

    assert recorded["held_out_ids"] == held_out_ids
    assert set(recorded["missed_ids"]).isdisjoint(held_out_ids)
    assert set(recorded["passed_ids"]).isdisjoint(held_out_ids)
    assert set(recorded["missed_ids"]) <= practice_ids
    assert job.status == "completed"


# ─── 6. Cartridge merge key-union for heterogeneous 16L + 24L adapters ───────

def _adapter_tensors(prefixes: list[str], rank: int = 2) -> dict[str, mx.array]:
    out = {}
    for i, pref in enumerate(prefixes):
        a = (mx.arange(4 * rank, dtype=mx.float32).reshape(4, rank) + i + 1) * 0.1
        b = (mx.arange(rank * 3, dtype=mx.float32).reshape(rank, 3) + i + 1) * 0.05
        out[f"{pref}.lora_a"] = a
        out[f"{pref}.lora_b"] = b
    return out


def test_merge_cartridges_knots_ties_fast_uses_union_of_adapter_keys():
    shallow = _adapter_tensors(["model.layers.0.q_proj", "model.layers.1.q_proj"])
    deep = _adapter_tensors(
        [
            "model.layers.0.q_proj",
            "model.layers.1.q_proj",
            "model.layers.16.q_proj",
            "model.layers.23.q_proj",
        ]
    )
    cfg = {"lora_parameters": {"rank": 2, "scale": 2.0}}
    loaded_items = [
        ("shallow_lobe", 1.0, shallow, cfg),
        ("deep_lobe", 1.0, deep, cfg),
    ]
    merged, used_rank = codec_mod.merge_cartridges_knots_ties_fast(
        loaded_items, density=0.55, r_cap=2, base_scale=2.0
    )
    merged_keys = {k for k, _ in merged}
    expected_prefixes = [
        "model.layers.0.q_proj",
        "model.layers.1.q_proj",
        "model.layers.16.q_proj",
        "model.layers.23.q_proj",
    ]
    for pref in expected_prefixes:
        assert f"{pref}.lora_a" in merged_keys, f"missing merged lora_a for {pref}"
        assert f"{pref}.lora_b" in merged_keys, f"missing merged lora_b for {pref}"
    assert len(merged_keys) == 8
    assert used_rank == 2
    for key, arr in merged:
        assert arr.shape[1 if key.endswith(".lora_a") else 0] == 2
