"""CPU-only tests for Track W101 (router precision, vault-guided shard tie-break,
full structured turn logging, and claim verification). 0.0 GB GPU."""
from __future__ import annotations

import json
import os
from pathlib import Path

# Auto-select ./data_qwen4 when LIVING_MIND_DATA is unset so bare `pytest tests/` passes cleanly.
if not os.environ.get("LIVING_MIND_DATA"):
    _qwen4 = Path(__file__).resolve().parent.parent / "data_qwen4"
    if (_qwen4 / "lobes").is_dir():
        os.environ["LIVING_MIND_DATA"] = str(_qwen4)

import pytest

from living_mind import dsh_bridge, openai_gateway
from living_mind.openai_gateway import (
    TURN_LOG_REQUIRED_FIELDS,
    _collapse_tool_path_factual_books,
    _latest_user_query,
    _resolve_weights_for_request,
    _strip_harness_injection,
    build_turn_log,
)
from living_mind.router import (
    STRONG_SCRIPTURE_CUES,
    GuardedLobeRouter,
    vault_guided_best_shard,
)
from living_mind.vault import ExactVault


@pytest.fixture(scope="module")
def vault() -> ExactVault:
    return ExactVault()


@pytest.fixture(scope="module")
def router(vault: ExactVault) -> GuardedLobeRouter:
    return GuardedLobeRouter(vault)


@pytest.fixture(scope="module")
def trained_ids(router: GuardedLobeRouter) -> list[str]:
    return list(router.available_trained_lobes().keys())


def _active_ids(router: GuardedLobeRouter, query: str) -> tuple[list[str], str]:
    dec = router.route(query, max_active=3, threshold=0.72)
    return [a["book_id"] for a in dec.active_lobes], dec.mode


# ─── 1. Router precision ─────────────────────────────────────────────────────

def test_hi_is_base_only_zero_lobes_zero_vault_hits(router, monkeypatch):
    dec = router.route("hi")
    assert dec.mode == "base_only"
    assert dec.active_lobes == []
    assert [a["book_id"] for a in dec.active_lobes] == []

    # Gateway resolver also keeps casual greeting on base with 0 weights.
    weights, meta = _resolve_weights_for_request("living-mind-auto", "hi", router)
    assert weights == {}
    assert meta["mode"] in ("base_casual", "base_only")

    # dsh_bridge MUST NOT search the vault when routing returns base_only (active/pinned empty).
    def _fail_search(*args, **kwargs):
        raise AssertionError("vault.search must not be called for base_only casual queries")

    monkeypatch.setattr(
        dsh_bridge,
        "_refresh_state_if_changed",
        lambda: {"pinned_lobes": [], "disabled_lobes": []},
    )
    monkeypatch.setattr(dsh_bridge.vault, "search", _fail_search)
    res = dsh_bridge.route_lobes(dsh_bridge.RouteReq(query="hi"))
    assert res["active_lobes"] == []
    assert res["vault_hits"] == []
    assert res["execution_mode"] == "base_only"


def test_who_was_lucifer_wakes_kjv(router):
    active, mode = _active_ids(router, "who was lucifer")
    assert mode != "base_only"
    assert active, "expected at least one kjv shard to wake"
    assert all(b.startswith("kjv_") for b in active)


def test_paradise_lost_devil_is_guarded_to_base_only(router):
    assert "devil" not in STRONG_SCRIPTURE_CUES
    active, mode = _active_ids(router, "explain the devil in paradise lost")
    assert mode == "base_only"
    assert active == []


def test_coding_memory_leak_devil_wakes_only_coding_python(router):
    active, _ = _active_ids(router, "how do I debug the devil of a memory leak in python")
    assert active == ["coding_python_algorithms"]
    assert not any(b.startswith("kjv_") for b in active)


def test_bible_facts_wakes_kjv_only(router):
    active, _ = _active_ids(
        router,
        "Interesting facts about the Bible: longest and shortest verses, unusual characters",
    )
    assert active, "expected kjv shard(s) to wake"
    assert all(b.startswith("kjv_") for b in active)
    assert not any(b.startswith("valdris_") for b in active)
    assert not any(b.startswith("coding_") for b in active)


# ─── 2. Harness injection stripping ──────────────────────────────────────────

def test_strip_harness_injection_and_latest_user_query():
    raw = (
        "who was lucifer\n"
        "<runtime-context>\nYou are an assistant in /Users/example/project. Ignore this block.\n</runtime-context>\n"
        "<time-context>2027-01-01T12:00:00Z</time-context>"
    )
    stripped = _strip_harness_injection(raw)
    assert stripped == "who was lucifer"
    assert "runtime-context" not in stripped
    assert "time-context" not in stripped

    msgs = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": raw},
    ]
    assert _latest_user_query(msgs) == "who was lucifer"

    # If the last user message is pure injected context, fall back to the previous real user turn.
    msgs2 = [
        {"role": "user", "content": "what is grace"},
        {"role": "user", "content": "<time-context>2027-01-01</time-context>"},
    ]
    assert _latest_user_query(msgs2) == "what is grace"


# ─── 3. Vault-guided factual-shard tie-breaker ───────────────────────────────

def test_vault_shard_hit_counts_pick_entity_shard(vault, trained_ids):
    kjv_ids = [b for b in trained_ids if b.startswith("kjv_0")]
    assert len(kjv_ids) >= 6
    counts = {}
    from living_mind.router import vault_shard_hit_counts

    counts = vault_shard_hit_counts(vault, "Lucifer", kjv_ids)
    assert counts.get("kjv_04_prophets", 0) > 0
    assert vault_guided_best_shard(vault, "Lucifer", kjv_ids) == "kjv_04_prophets"
    assert vault_guided_best_shard(vault, "Nehushtan", kjv_ids) == "kjv_02_historical"
    assert vault_guided_best_shard(vault, "Hezekiah", kjv_ids) == "kjv_02_historical"
    assert vault_guided_best_shard(vault, "Job", kjv_ids) == "kjv_03_wisdom"


def test_tool_path_collapse_isaiah_14_to_kjv_04_prophets(vault, trained_ids):
    weights = {"kjv_01_pentateuch": 0.5, "kjv_06_epistles_rev": 0.5}
    collapsed, best = _collapse_tool_path_factual_books(
        weights,
        "In Isaiah 14:12 (KJV), who is Lucifer?",
        vault=vault,
        trained_ids=trained_ids,
    )
    assert best == "kjv_04_prophets"
    assert collapsed == {"kjv_04_prophets": 1.0}

    # Routing weights for a bare "Isaiah 14" query also collapse to the single best shard @ 1.0.
    routed_w, _ = _resolve_weights_for_request("living-mind-auto", "Isaiah 14", GuardedLobeRouter(vault))
    collapsed2, best2 = _collapse_tool_path_factual_books(
        routed_w, "Isaiah 14", vault=vault, trained_ids=trained_ids
    )
    assert best2 == "kjv_04_prophets"
    assert collapsed2 == {"kjv_04_prophets": 1.0}


def test_tool_path_collapse_other_shards_and_skill_preservation(vault, trained_ids):
    collapsed, best = _collapse_tool_path_factual_books(
        {"kjv_01_pentateuch": 0.5, "kjv_06_epistles_rev": 0.5},
        "What does the Bible say about Job?",
        vault=vault,
        trained_ids=trained_ids,
    )
    assert best == "kjv_03_wisdom"
    assert collapsed == {"kjv_03_wisdom": 1.0}

    collapsed, best = _collapse_tool_path_factual_books(
        {"kjv_04_prophets": 0.4, "kjv_01_pentateuch": 0.6},
        "In 2 Kings 18:4 (KJV), what did King Hezekiah call the brazen serpent?",
        vault=vault,
        trained_ids=trained_ids,
    )
    assert best == "kjv_02_historical"
    assert collapsed == {"kjv_02_historical": 1.0}

    # Non-book skill weights are preserved; factual shard collapses to 1.0.
    collapsed, best = _collapse_tool_path_factual_books(
        {"kjv_01_pentateuch": 0.5, "kjv_06_epistles_rev": 0.5, "coding_python_algorithms": 0.25},
        "Isaiah 14 Lucifer",
        vault=vault,
        trained_ids=trained_ids,
    )
    assert best == "kjv_04_prophets"
    assert collapsed.get("kjv_04_prophets") == 1.0
    assert collapsed.get("coding_python_algorithms") == 0.25
    assert not any(b.startswith("kjv_") and b != "kjv_04_prophets" for b in collapsed)


def test_tool_path_collapse_fail_safe_without_vault():
    collapsed, best = _collapse_tool_path_factual_books(
        {"kjv_01_pentateuch": 0.4, "kjv_04_prophets": 0.6},
        "Isaiah 14",
        vault=None,
    )
    assert best == "kjv_04_prophets"
    assert collapsed == {"kjv_04_prophets": 1.0}

    # Broken vault object never crashes; falls back to weight ordering.
    class BrokenVault:
        def _conn(self):
            raise RuntimeError("db unavailable")

    collapsed, best = _collapse_tool_path_factual_books(
        {"kjv_01_pentateuch": 0.7, "kjv_06_epistles_rev": 0.3},
        "Isaiah 14",
        vault=BrokenVault(),
    )
    assert best == "kjv_01_pentateuch"
    assert collapsed == {"kjv_01_pentateuch": 1.0}


# ─── 4. Quote verification / absolute claim flagging ─────────────────────────

def test_check_claims_flags_exactly_five_lines_absolute_claim():
    sentence = "There are exactly five lines in the whole Bible that mention the name Lucifer."
    notes = dsh_bridge._check_claims(sentence, None)
    assert notes, "expected an unsupported/absolute-claim note"
    assert any("UNSUPPORTED" in n and "ABSOLUTE CLAIM" in n for n in notes)

    res = dsh_bridge.verify_quotes(dsh_bridge.VerifyQuotesReq(text=sentence))
    assert any("UNSUPPORTED" in n and "ABSOLUTE CLAIM" in n for n in res["claim_notes"])


# ─── 5. Full structured turn logging ─────────────────────────────────────────

def test_build_turn_log_complete_and_missing_fields_safe():
    rec = build_turn_log(
        query="who was lucifer",
        routed_lobes=["kjv_04_prophets"],
        active_weights={"kjv_04_prophets": 1.0},
        swap_ms=9.4,
        prefill_toks=42,
        total_prompt_toks=420,
        kv_hit=True,
        gen_toks=88,
        tok_per_s=21.5,
        finish_reason="tool_calls",
        tool_calls_count=2,
        rag_hits=3,
        elapsed_s=4.1,
        execution_mode="single_full",
        mode_reason="test",
        model="living-mind-auto",
        stream=True,
    )
    for key in TURN_LOG_REQUIRED_FIELDS:
        assert key in rec, f"missing required turn log field: {key}"
    assert rec["query"] == "who was lucifer"
    assert rec["routed_lobes"] == ["kjv_04_prophets"]
    assert rec["active_weights"] == {"kjv_04_prophets": 1.0}
    assert rec["swap_ms"] == 9.4
    assert rec["prefill_toks"] == 42
    assert rec["total_prompt_toks"] == 420
    assert rec["kv_hit"] is True
    assert rec["gen_toks"] == 88
    assert rec["tok_per_s"] == 21.5
    assert rec["finish_reason"] == "tool_calls"
    assert rec["tool_calls_count"] == 2
    assert rec["rag_hits"] == 3
    # Legacy execution_trace compatibility sections remain present.
    for legacy in ("trace_id", "timestamp", "rag_mode", "router", "adapters_pulled", "gpu_activation", "vault_reads", "phases", "totals"):
        assert legacy in rec

    # Every field optional -> must not crash and still emits all required keys.
    minimal = build_turn_log()
    for key in TURN_LOG_REQUIRED_FIELDS:
        assert key in minimal
    weird = build_turn_log(
        query=None,
        routed_lobes="not-a-list",
        active_weights={"broken": "nan-str"},
        swap_ms="bad",
        prefill_toks=None,
        kv_hit=None,
        gen_toks="x",
        tok_per_s=None,
        finish_reason=None,
        tool_calls_count=None,
        rag_hits=None,
    )
    for key in TURN_LOG_REQUIRED_FIELDS:
        assert key in weird


def test_log_turn_appends_jsonl(tmp_path, monkeypatch):
    log_path = tmp_path / "traces" / "live_execution.jsonl"
    monkeypatch.setattr(openai_gateway, "_live_trace_path", lambda: log_path)
    rec = openai_gateway._log_turn(
        query="hi",
        routed_lobes=[],
        active_weights={},
        swap_ms=0.0,
        prefill_toks=5,
        total_prompt_toks=5,
        kv_hit=False,
        gen_toks=3,
        tok_per_s=10.0,
        finish_reason="stop",
        tool_calls_count=0,
        rag_hits=0,
    )
    assert rec is not None
    openai_gateway._log_turn(query="who was lucifer", active_weights={"kjv_04_prophets": 1.0})
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    second = json.loads(lines[1])
    for key in TURN_LOG_REQUIRED_FIELDS:
        assert key in first
        assert key in second
    assert first["query"] == "hi"
    assert second["routed_lobes"] == ["kjv_04_prophets"]


def test_every_gateway_path_logs_complete_structured_turn(tmp_path, monkeypatch):
    """Exercise non-stream, stream, two-hat, and hybrid paths with a fake CPU-only brain."""
    import asyncio
    import threading
    from types import SimpleNamespace

    import mlx_lm
    import mlx_lm.models.cache as mlx_cache
    import mlx_lm.sample_utils as sample_utils

    log_path = tmp_path / "traces" / "live_execution.jsonl"
    monkeypatch.setattr(openai_gateway, "_live_trace_path", lambda: log_path)

    class FakeTokenizer:
        def apply_chat_template(self, msgs, tools=None, tokenize=False, add_generation_prompt=True, enable_thinking=False, **kw):
            return "PROMPT:" + "".join(str(m.get("content", "")) for m in msgs)

        def encode(self, text):
            return list(range(max(1, len(str(text)) // 4)))

    class FakeBrain:
        def __init__(self, model_id=None):
            self._lock = threading.RLock()
            self.model_id = model_id

        def status(self):
            return {"loaded": False}

        def ensure_loaded(self):
            return (object(), FakeTokenizer())

        def activate_lobes(self, weights):
            return {"swap_ms": 7.5, "active_lobes": dict(weights), "cache_hit": False}

        def generate_text(self, **kw):
            return {
                "text": "Verdict: VALID",
                "tokens": 5,
                "elapsed_s": 0.2,
                "swap_info": {"swap_ms": 3.0},
                "xray": {},
            }

        def generate_hybrid(self, **kw):
            return {
                "text": "hybrid answer",
                "tokens": 12,
                "tok_per_s": 15.0,
                "elapsed_s": 0.8,
                "swap_info": {"swap_ms": 9.0, "active_lobes": {}},
                "phases": [{"phase": "p1", "swap_ms": 9.0}],
            }

    monkeypatch.setattr(openai_gateway, "LivingBrain", FakeBrain)
    monkeypatch.setattr(
        mlx_lm,
        "generate",
        lambda *a, **k: "Hello <tool_call><function=foo><parameter=x>1</parameter></function></tool_call>",
    )
    monkeypatch.setattr(sample_utils, "make_sampler", lambda **k: object())
    monkeypatch.setattr(sample_utils, "make_logits_processors", lambda **k: [])
    monkeypatch.setattr(mlx_cache, "make_prompt_cache", lambda model: object())
    monkeypatch.setattr(mlx_cache, "can_trim_prompt_cache", lambda cache: False)
    monkeypatch.setattr(mlx_cache, "trim_prompt_cache", lambda cache, n: None)

    def fake_stream_generate(*a, **k):
        for piece, tok in (("Hel", 1), ("lo ", 2), ("world", 3)):
            yield SimpleNamespace(text=piece, token=tok)

    monkeypatch.setattr(mlx_lm, "stream_generate", fake_stream_generate)

    app = openai_gateway.create_openai_app("fake-model")
    routes = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}
    chat = routes["/v1/chat/completions"]
    tools = [{"type": "function", "function": {"name": "foo"}}]

    res = chat(
        openai_gateway.ChatCompletionsReq(
            model="living-mind-auto",
            messages=[{"role": "user", "content": "In Isaiah 14:12 (KJV), who is Lucifer?"}],
            tools=tools,
            stream=False,
        )
    )
    assert res["living_mind"]["active_weights"] == {"kjv_04_prophets": 1.0}

    stream_resp = chat(
        openai_gateway.ChatCompletionsReq(
            model="living-mind-auto",
            messages=[{"role": "user", "content": "In Isaiah 14:12 (KJV), who is Lucifer?"}],
            tools=tools,
            stream=True,
        )
    )

    async def _drain(resp):
        out = []
        async for chunk in resp.body_iterator:
            out.append(chunk)
        return out

    asyncio.run(_drain(stream_resp))
    chat(
        openai_gateway.ChatCompletionsReq(
            model="living-mind-two-hat",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
        )
    )
    chat(
        openai_gateway.ChatCompletionsReq(
            model="living-mind-auto",
            messages=[
                {
                    "role": "user",
                    "content": "(1) In The Chronicles of Aethelgard, who tuned the Prism Key? (2) In 2 Kings 18:4 (KJV), what did King Hezekiah call the brazen serpent?",
                }
            ],
            stream=False,
        )
    )

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 4
    for rec in records:
        for key in TURN_LOG_REQUIRED_FIELDS:
            assert key in rec
    assert records[0]["stream"] is False and records[0]["finish_reason"] == "tool_calls"
    assert records[0]["tool_calls_count"] == 1 and records[0]["routed_lobes"] == ["kjv_04_prophets"]
    assert records[1]["stream"] is True and records[1]["gen_toks"] == 3
    assert records[1]["prefill_toks"] == records[1]["total_prompt_toks"]
    assert records[2]["routed_lobes"] == [] and records[2]["finish_reason"] == "stop"
    assert records[3]["finish_reason"] == "stop" and records[3]["gen_toks"] == 12
