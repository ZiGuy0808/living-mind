import sys
import types

import mlx.core as mx


# ---- Stub heavy deps not needed for unit-testing cache helpers ----
for _mod in ("fastapi", "fastapi.responses", "pydantic"):
    if _mod not in sys.modules:
        _m = types.ModuleType(_mod)
        if _mod == "fastapi":
            class _FastAPI:
                def __init__(self, *a, **k): pass
                def get(self, *a, **k):
                    def deco(fn): return fn
                    return deco
                def post(self, *a, **k):
                    def deco(fn): return fn
                    return deco
            _m.FastAPI = _FastAPI
            _m.HTTPException = Exception
        elif _mod == "fastapi.responses":
            _m.StreamingResponse = object
        elif _mod == "pydantic":
            class _BaseModel:
                def __init__(self, **kw):
                    for k, v in kw.items():
                        setattr(self, k, v)
            _m.BaseModel = _BaseModel
            _m.ConfigDict = dict
        sys.modules[_mod] = _m

# ---- Stub living_mind submodules to avoid heavy deps (we only test cache helpers) ----
from pathlib import Path as _Path

def _stub_mod(name, attrs=None):
    m = types.ModuleType(name)
    for k, v in (attrs or {}).items():
        setattr(m, k, v)
    sys.modules.setdefault(name, m)
    return m

_stub_mod("living_mind.config", {
    "DATA_DIR": _Path("/tmp/lm_test"),
    "DEFAULT_MODEL_ID": "test-model",
    "LOBES_DIR": _Path("/tmp/lm_test/lobes"),
    "ensure_dirs": lambda: None,
})
class _LivingBrain:
    def __init__(self, *a, **k): pass
    def status(self): return {}
_stub_mod("living_mind.brain", {
    "LivingBrain": _LivingBrain,
    "clean_model_output": lambda *a, **k: "",
    "format_chat_prompt": lambda *a, **k: "",
})
_stub_mod("living_mind.execution_trace", {
    "choose_execution_mode": lambda *a, **k: ("single", ""),
    "read_recent_traces": lambda *a, **k: [],
})
class _Router:
    def __init__(self, *a, **k): pass
    def available_trained_lobes(self): return {}
    def route(self, *a, **k):
        class D: mode='base'; route_ms=0.0; active_lobes=[]
        return D()
_stub_mod("living_mind.router", {
    "FACTUAL_SHARD_PREFIXES": (),
    "GuardedLobeRouter": _Router,
    "factual_shard_family": lambda *a, **k: None,
    "sibling_factual_shards": lambda *a, **k: [],
    "vault_guided_best_shard": lambda *a, **k: None,
})
class _Vault:
    def __init__(self, *a, **k): pass
    def search(self, *a, **k): return [], 0.0
_stub_mod("living_mind.vault", {"ExactVault": _Vault})

# ---- Mock mlx_lm.models.cache before importing gateway ----
class FakeArraysCache:
    """Non-trimmable hybrid cache layer (like GatedDeltaNet ArraysCache)."""

    def __init__(self, name: str = "layer"):
        # state contains mx arrays + nested metadata to prove deep-copy.
        self.state = (
            mx.array([0.0, 1.0], dtype=mx.float32),
            {"meta": [1, 2, 3]},
        )
        self.offset = 0
        self.name = name

    def is_trimmable(self) -> bool:
        return False


class FakeKVCache:
    """Trimmable KV cache layer."""

    def __init__(self):
        self.state = (mx.array([[1.0]], dtype=mx.float32), mx.array([[2.0]], dtype=mx.float32))
        self.offset = 0
        self._trimmed = 0

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        self._trimmed += n
        self.offset = max(0, self.offset - n)
        return n


def _make_prompt_cache(model=None):
    # model may carry a spec for test control
    spec = getattr(model, "cache_spec", None)
    if spec == "kv":
        return [FakeKVCache(), FakeKVCache()]
    return [FakeArraysCache("l0"), FakeArraysCache("l1")]


def _can_trim_prompt_cache(cache):
    if not cache:
        return False
    return all(getattr(c, "is_trimmable", lambda: False)() for c in cache)


def _trim_prompt_cache(cache, num_tokens):
    if not cache or num_tokens <= 0:
        return None
    if not _can_trim_prompt_cache(cache):
        return None
    for c in cache:
        c.trim(num_tokens)
    return None


# Install mock mlx_lm modules
mlx_lm = types.ModuleType("mlx_lm")
mlx_lm_models = types.ModuleType("mlx_lm.models")
mlx_lm_cache = types.ModuleType("mlx_lm.models.cache")
mlx_lm_cache.make_prompt_cache = _make_prompt_cache
mlx_lm_cache.can_trim_prompt_cache = _can_trim_prompt_cache
mlx_lm_cache.trim_prompt_cache = _trim_prompt_cache
mlx_lm.models = mlx_lm_models
sys.modules.setdefault("mlx_lm", mlx_lm)
sys.modules.setdefault("mlx_lm.models", mlx_lm_models)
sys.modules["mlx_lm.models.cache"] = mlx_lm_cache

# Now import the module under test
from living_mind.openai_gateway import (  # noqa: E402
    _deepcopy_cache,
    prepare_prompt_and_cache,
)


class FakeTokenizer:
    """Deterministic tokenizer: stable token ids per piece + marker-aware encoding."""

    def __init__(self):
        self._vocab = {}
        self._next = 10

    def _id_for(self, s: str) -> int:
        if s not in self._vocab:
            self._vocab[s] = self._next
            self._next += 1
        return self._vocab[s]

    def encode(self, text: str, add_special_tokens: bool = True):
        # Keep special markers as atomic tokens so boundary search is deterministic.
        markers = ["<|im_start|>system", "<|im_start|>user", "<|im_start|>assistant", "<time-context>", "</time-context>"]
        # Tokenize by splitting around markers.
        tokens = []
        i = 0
        # also make the static system body large enough (>=256 tokens)
        while i < len(text):
            matched = None
            for m in markers:
                if text.startswith(m, i):
                    matched = m
                    break
            if matched:
                tokens.append(self._id_for(matched))
                i += len(matched)
                continue
                # chunk regular text into small pieces to create many tokens
            # advance by 1 char to avoid skipping markers that start mid-chunk
            ch = text[i]
            if ch.strip() == "":
                tokens.append(self._id_for("<ws>"))
            else:
                # accumulate a short word-ish token for efficiency
                j = i + 1
                while j < len(text) and j - i < 4:
                    # stop if a marker starts here
                    if any(text.startswith(m, j) for m in markers):
                        break
                    if text[j].strip() == "":
                        break
                    j += 1
                chunk = text[i:j]
                tokens.append(self._id_for(chunk))
                i = j
                continue
            i += 1
        # Pad short prompts to ensure we can form >=256 static prefix in tests.
        return tokens


class FakeModel:
    def __init__(self, cache_spec="arrays"):
        self.cache_spec = cache_spec
        self.prefill_calls = []  # list of token lists that were prefilled

    def __call__(self, input_ids, cache=None):
        # record prefill call (input_ids shape is [1, n])
        try:
            toks = input_ids.tolist()[0]
        except Exception:
            toks = list(input_ids)
        self.prefill_calls.append(list(toks))
        # mutate cache to simulate real prefill (changes state/offset)
        if cache:
            for layer_idx, layer in enumerate(cache):
                layer.offset = getattr(layer, "offset", 0) + len(toks)
                # mutate mx array state in place-like manner by replacing with new array
                # (real caches update state arrays; deepcopy must protect checkpoint)
                a = mx.array([float(len(toks) + layer_idx), float(layer.offset)], dtype=mx.float32)
                b = [len(toks), layer.offset, layer_idx]
                layer.state = (a, {"meta": b})
        return None


def _make_prompt(static_pad: int = 1600, time_ctx: str = "t1", user: str = "hello"):
    # static_pad controls size of system prefix before <time-context>
    static_body = "S" * static_pad
    return (
        "<|im_start|>system\n"
        + static_body
        + "\n<time-context>"
        + time_ctx
        + "</time-context>\n"
        + "<|im_start|>user\n"
        + user
        + "\n<|im_start|>assistant\n"
    )


def _state_signature(cache):
    # capture values to detect mutation
    sig = []
    for layer in cache:
        a, meta = layer.state
        m = meta["meta"]; sig.append((a.tolist(), m.tolist() if hasattr(m, "tolist") else list(m), int(layer.offset)))
    return sig


def test_static_prefix_checkpoint_reused_across_time_context_changes():
    model = FakeModel(cache_spec="arrays")
    tok = FakeTokenizer()
    kv_state = {"sig": None, "tokens": [], "cache": None}

    sig = (("lora_a", 1.0),)
    p1 = _make_prompt(static_pad=1600, time_ctx="2026-01-01 10:00", user="question one")
    pt1, cache1, full1, hit1, hit_type1 = prepare_prompt_and_cache(model, tok, p1, sig, kv_state)

    assert hit1 is True
    assert hit_type1 == "static_ckpt"
    assert len(pt1) < len(full1)  # only suffix returned
    # prefix was prefilled once (manual build)
    assert len(model.prefill_calls) >= 1
    first_prefill_tokens = model.prefill_calls[0]
    assert len(first_prefill_tokens) >= 256

    # Save checkpoint state snapshot
    assert "static_ckpts" in kv_state and len(kv_state["static_ckpts"]) == 1
    ckpt_cache = kv_state["static_ckpts"][0]["cache"]
    ckpt_sig_before = _state_signature(ckpt_cache)

    # Simulate generation mutating the live working cache (as stream_generate would).
    for layer in cache1:
        layer.offset = 9999
        layer.state = (mx.array([999.0, 999.0], dtype=mx.float32), {"meta": [9, 9, 9]})
    # Simulate end-of-turn kv_state update like gateway does
    kv_state["sig"] = sig
    kv_state["tokens"] = list(full1) + [501, 502]
    kv_state["cache"] = cache1

    # Turn 2: same static prefix, different time-context and user message
    p2 = _make_prompt(static_pad=1600, time_ctx="2026-01-01 10:05", user="question two DIFFERENT")
    full2 = tok.encode(p2)
    # Ensure static prefix tokens are identical but full prompt differs
    boundary_prefix = full1[: len(full1) - len(pt1)]
    boundary_prefix2 = full2[: len(boundary_prefix)]
    assert boundary_prefix2 == boundary_prefix
    assert full2 != full1

    calls_before = len(model.prefill_calls)
    pt2, cache2, full2b, hit2, hit_type2 = prepare_prompt_and_cache(model, tok, p2, sig, kv_state)

    assert hit2 is True
    assert hit_type2 == "static_ckpt"
    assert len(pt2) < len(full2b)
    # NO extra model prefill calls for the static prefix on reuse
    assert len(model.prefill_calls) == calls_before

    # Returned cache is a deep copy (different object) and checkpoint not mutated
    assert cache2 is not ckpt_cache
    assert cache2[0] is not ckpt_cache[0]
    ckpt_sig_after = _state_signature(ckpt_cache)
    assert ckpt_sig_after == ckpt_sig_before

    # Mutating working cache2 must not mutate checkpoint
    cache2[0].offset = 7777
    cache2[0].state = (mx.array([7.0], dtype=mx.float32), {"meta": [7]})
    assert _state_signature(ckpt_cache) == ckpt_sig_before


def test_static_prefix_checkpoint_invalidated_on_sig_change():
    model = FakeModel(cache_spec="arrays")
    tok = FakeTokenizer()
    kv_state = {"sig": None, "tokens": [], "cache": None}

    sig_a = (("lora_a", 1.0),)
    sig_b = (("lora_b", 1.0),)  # different active LoRA
    p1 = _make_prompt(static_pad=1600, time_ctx="t1", user="q1")
    pt1, cache1, full1, hit1, hit_type1 = prepare_prompt_and_cache(model, tok, p1, sig_a, kv_state)
    assert hit_type1 == "static_ckpt"
    kv_state["sig"] = sig_a
    kv_state["tokens"] = list(full1) + [1]
    kv_state["cache"] = cache1

    calls_before = len(model.prefill_calls)
    p2 = _make_prompt(static_pad=1600, time_ctx="t2", user="q2")
    pt2, cache2, full2, hit2, hit_type2 = prepare_prompt_and_cache(model, tok, p2, sig_b, kv_state)

    # Different sig => cannot reuse A's checkpoint; must build for B (prefill happens again)
    assert hit_type2 == "static_ckpt"
    assert len(model.prefill_calls) > calls_before
    # Table bounded and contains B
    assert len(kv_state["static_ckpts"]) <= 2
    assert any(entry["key"][0] == tuple(sig_b) for entry in kv_state["static_ckpts"])


def test_exact_extension_still_hits():
    model = FakeModel(cache_spec="arrays")
    tok = FakeTokenizer()
    kv_state = {"sig": None, "tokens": [], "cache": None}
    sig = (("base", 1.0),)

    p1 = _make_prompt(static_pad=1600, time_ctx="t1", user="hello")
    pt1, cache1, full1, hit1, hit_type1 = prepare_prompt_and_cache(model, tok, p1, sig, kv_state)
    # first turn builds static checkpoint (static_ckpt) because boundary exists
    assert hit_type1 in ("static_ckpt", "miss")

    # simulate generation appending tokens
    kv_state["sig"] = sig
    kv_state["tokens"] = list(full1) + [77, 88]
    kv_state["cache"] = cache1

    # exact extension: next prompt is previous prompt + generated + new user turn
    # Build an "extended" prompt by appending user2 to the text; easier to simulate via tokens directly
    # by constructing a prompt whose tokens start with kv_state["tokens"].
    # We'll fake by calling with a prompt that encodes to same prefix + extra.
    # Use tokenizer to build: p2 starts with p1 and adds more.
    p2 = p1 + " more"
    full2 = tok.encode(p2)
    # Force exact extension condition by making kv_state tokens a prefix of full2
    kv_state["tokens"] = list(full2[:-5])
    kv_state["cache"] = cache1
    pt2, cache2, full2b, hit2, hit_type2 = prepare_prompt_and_cache(model, tok, p2, sig, kv_state)
    assert hit2 is True
    assert hit_type2 == "exact_ext"
    assert pt2 == full2b[len(kv_state["tokens"]):]
    assert cache2 is cache1


def test_trimmable_cache_uses_trim_path():
    model = FakeModel(cache_spec="kv")
    tok = FakeTokenizer()
    kv_state = {"sig": None, "tokens": [], "cache": None}
    sig = (("base", 1.0),)

    p1 = _make_prompt(static_pad=1600, time_ctx="t1", user="hello")
    pt1, cache1, full1, hit1, hit_type1 = prepare_prompt_and_cache(model, tok, p1, sig, kv_state)
    # For trimmable caches, static ckpt may also apply; but we care that trim path works when appropriate.
    kv_state["sig"] = sig
    kv_state["tokens"] = list(full1) + [10, 11, 12]
    kv_state["cache"] = cache1

    # Create a prompt that shares prefix but diverges after 300 tokens and is trimmable.
    # We'll construct by taking full1 tokens and changing tail; easier to use direct token logic.
    # Build prompt p2 different after a long common prefix.
    p2 = _make_prompt(static_pad=1600, time_ctx="t1-changed", user="hello")
    full2 = tok.encode(p2)
    # Ensure it diverges but shares >=128
    lcp = 0
    for a, b in zip(full1, full2):
        if a == b:
            lcp += 1
        else:
            break
    assert lcp >= 128
    assert lcp < len(kv_state["tokens"])

    pt2, cache2, full2b, hit2, hit_type2 = prepare_prompt_and_cache(model, tok, p2, sig, kv_state)
    # Should use trimmed path for trimmable cache (preferred over static ckpt when lcp>=128 and trimmable)
    assert hit2 is True
    assert hit_type2 == "trimmed"
    assert pt2 == full2b[lcp:]
    assert cache2 is cache1


def test_static_ckpt_table_bounded_to_max_two():
    model = FakeModel(cache_spec="arrays")
    tok = FakeTokenizer()
    kv_state = {"sig": None, "tokens": [], "cache": None}

    # create 3 different sigs => 3 different ckpt keys; table must stay <=2
    for i in range(3):
        sig = ((f"lora_{i}", 1.0),)
        p = _make_prompt(static_pad=1600, time_ctx=f"t{i}", user=f"q{i}")
        prepare_prompt_and_cache(model, tok, p, sig, kv_state)
        # simulate turn end
        # (not necessary for table size check; store happens during prepare)
    assert len(kv_state.get("static_ckpts", [])) <= 2
