from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Iterator, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from .brain import LivingBrain, clean_model_output, format_chat_prompt
from .config import DATA_DIR, DEFAULT_MODEL_ID, LOBES_DIR, ensure_dirs
from .execution_trace import choose_execution_mode, read_recent_traces
from .router import (
    FACTUAL_SHARD_PREFIXES,
    GuardedLobeRouter,
    factual_shard_family,
    sibling_factual_shards,
    vault_guided_best_shard,
)
from .vault import ExactVault

ensure_dirs()

BRIDGE_STATE_PATH = DATA_DIR / "dsh_bridge_state.json"

AVAILABLE_MODELS = [
    {
        "id": "living-mind-auto",
        "object": "model",
        "created": 1767052800,
        "owned_by": "living-mind-mlx",
        "description": "Auto-routes (~6 ms CPU) & hot-swaps 3.4-12.8 MB cartridge weights live on GPU (~9 ms). 0% forced RAG.",
    },
    {
        "id": "living-mind-two-hat",
        "object": "model",
        "created": 1767052800,
        "owned_by": "living-mind-mlx",
        "description": "Two-Hat Society: Fast Specialist Cartridge solves -> 9 ms swap to 0.9 MB Rank-4 Critic -> Surgical Fix if error detected!",
    },
    {
        "id": "living-mind-auto-rag",
        "object": "model",
        "created": 1767052800,
        "owned_by": "living-mind-mlx",
        "description": "Hot-swaps 12.76 MB cartridge weights on GPU + injects verified HippoRAG 2 Lossless Vault passages.",
    },
    {
        "id": "living-mind-base",
        "object": "model",
        "created": 1767052800,
        "owned_by": "living-mind-mlx",
        "description": "Pure frozen base Qwen 4 (0 cartridges swapped, 0% RAG) for side-by-side A/B testing.",
    },
]


def _load_hub_pins_and_disabled() -> tuple[list[str], set[str]]:
    if not BRIDGE_STATE_PATH.exists():
        return [], set()
    try:
        data = json.loads(BRIDGE_STATE_PATH.read_text())
        pinned = [str(x) for x in data.get("pinned_lobes", [])]
        disabled = {str(x) for x in data.get("disabled_lobes", [])}
        return pinned, disabled
    except Exception:
        return [], set()


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
        return "\n".join(parts)
    return str(content or "")


def _normalize_messages(raw_msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in raw_msgs:
        role = str(m.get("role") or "user")
        if role == "tool":
            text = _flatten_content(m.get("content"))
            tmsg: dict[str, Any] = {"role": "tool", "content": text}
            if m.get("name"):
                tmsg["name"] = str(m["name"])
            if m.get("tool_call_id"):
                tmsg["tool_call_id"] = str(m["tool_call_id"])
            out.append(tmsg)
            continue
        if role not in ("system", "user", "assistant"):
            role = "user"
        text = _flatten_content(m.get("content"))
        msg: dict[str, Any] = {"role": role, "content": text}
        if role == "assistant" and isinstance(m.get("tool_calls"), list) and m["tool_calls"]:
            # Qwen 4's Jinja template requires tool_calls[].function.arguments to be a dict!
            fixed_calls = []
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = dict(tc.get("function") or {})
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args) if args.strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except Exception:
                        fn["arguments"] = {}
                elif not isinstance(args, dict):
                    fn["arguments"] = {}
                fixed_tc = {
                    "id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:10]}"),
                    "type": "function",
                    "function": fn,
                }
                fixed_calls.append(fixed_tc)
            if fixed_calls:
                msg["tool_calls"] = fixed_calls
        if text.strip() or role == "user" or "tool_calls" in msg:
            out.append(msg)
    return out


_TOOL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def _coerce_param_val(raw_val: str) -> Any:
    s = raw_val.strip()
    if s in ("true", "True"):
        return True
    if s in ("false", "False"):
        return False
    if s in ("null", "None"):
        return None
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except Exception:
            return s
    if re.fullmatch(r"-?\d+", s):
        try:
            return int(s)
        except Exception:
            return s
    if re.fullmatch(r"-?\d+\.\d+", s):
        try:
            return float(s)
        except Exception:
            return s
    return s


def _extract_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """
    Parse BOTH Qwen 4 XML `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`
    AND JSON `<tool_call>{"name":..., "arguments":...}</tool_call>` into OpenAI `tool_calls`.
    """
    calls: list[dict[str, Any]] = []
    for m in _TOOL_BLOCK_RE.finditer(text):
        body = m.group(1).strip()
        # 1. Qwen 4 XML format
        fm = _XML_FUNC_RE.search(body)
        if fm:
            fn_name = fm.group(1).strip()
            fn_body = fm.group(2)
            args_dict: dict[str, Any] = {}
            for pm in _XML_PARAM_RE.finditer(fn_body):
                k = pm.group(1).strip()
                v = _coerce_param_val(pm.group(2))
                args_dict[k] = v
            if fn_name:
                calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": json.dumps(args_dict),
                        },
                    }
                )
            continue

        # 2. Fallback JSON format
        try:
            obj = json.loads(body)
            fn_name = str(obj.get("name") or "").strip()
            args = obj.get("arguments", {})
            if fn_name:
                calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": json.dumps(args) if not isinstance(args, str) else args,
                        },
                    }
                )
        except Exception:
            continue
    cleaned = _TOOL_BLOCK_RE.sub("", text).strip()
    return cleaned, calls


def _build_prompt_with_tools(
    tokenizer: Any,
    msgs: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]],
    enable_thinking: bool,
) -> str:
    if tools and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                msgs,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            try:
                return tokenizer.apply_chat_template(
                    msgs,
                    tools=tools,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        except Exception:
            pass
    simple_msgs = [{"role": m["role"] if m["role"] in ("system", "user", "assistant") else "user", "content": str(m.get("content") or "")} for m in msgs]
    return format_chat_prompt(tokenizer, simple_msgs, enable_thinking=enable_thinking)


_INJECTED_BLOCK_RE = re.compile(r"<([A-Za-z][\w:-]*)(?:\s[^>]*)?>.*?</\1>", re.DOTALL)
_INJECTED_LINE_RE = re.compile(
    r"^\s*(?:\[?(?:system[- ]reminder|runtime[- ]context|time[- ]context|context injection)\]?[:\s].*)$",
    re.IGNORECASE | re.MULTILINE,
)


def _strip_harness_injection(text: str) -> str:
    """Remove harness-injected wrappers (<runtime-context>, <system-reminder>, time context...)
    so routing sees only what the human actually typed."""
    t = _INJECTED_BLOCK_RE.sub(" ", text)
    t = _INJECTED_LINE_RE.sub(" ", t)
    return t.strip()


def _latest_user_query(msgs: list[dict[str, str]]) -> str:
    for m in reversed(msgs):
        if m["role"] == "user":
            cleaned = _strip_harness_injection(m["content"])
            if cleaned:
                return cleaned
    return ""


def _resolve_weights_for_request(
    model_name: str,
    query: str,
    router: GuardedLobeRouter,
) -> tuple[dict[str, float], dict[str, Any]]:
    """
    Decide which .safetensors LoRA cartridge weights to hot-swap on GPU for this turn.
    Honors Living Mind Hub pins/disables in `dsh_bridge_state.json`.
    """
    if model_name == "living-mind-base":
        return {}, {"mode": "base_only", "route_ms": 0.0, "active_lobes": []}

    pinned, disabled = _load_hub_pins_and_disabled()
    trained = router.available_trained_lobes()

    # Explicit single-lobe selection via `living-mind:<lobe_id>`
    if model_name.startswith("living-mind:"):
        lid = model_name.split(":", 1)[1].strip()
        if lid in trained and lid not in disabled:
            return {lid: 1.0}, {
                "mode": "explicit_lobe",
                "route_ms": 0.0,
                "active_lobes": [{"book_id": lid, "weight": 1.0}],
            }

    # Keep casual short greetings / title-gen helpers cleanly on pure base (0 swap overhead)
    q_clean = re.sub(r"[^a-z0-9\s]", "", query.lower()).strip()
    casual_greetings = {"hi", "hey", "hello", "yo", "sup", "thanks", "thank you", "ok", "okay", "test", "testing"}
    if not pinned and (
        q_clean in casual_greetings
        or len(q_clean) < 5
        or query.lower().startswith(("generate a short title", "summarize this conversation title", "write a concise title"))
    ):
        return {}, {"mode": "base_casual", "route_ms": 0.0, "active_lobes": []}

    # Auto-route on CPU (~6 ms); threshold=0.72 avoids false-positive wakeups on generic chat
    # while waking real domain queries (Bible, Physics, Math, Chem, Bio, Books) cleanly!
    decision = router.route(query, max_active=2, threshold=0.72)
    chosen: dict[str, float] = {}
    for a in decision.active_lobes:
        bid = a["book_id"]
        if bid not in disabled and bid in trained:
            chosen[bid] = float(a.get("weight", 1.0))

    # Merge any Hub-pinned sealed cartridges
    for pid in pinned:
        if pid not in disabled and pid in trained and pid not in chosen:
            chosen[pid] = 1.0

    # Keep total rank crisp (at most 2 simultaneous cartridges unless explicitly pinned)
    if len(chosen) > 2 and not pinned:
        top2 = sorted(chosen.items(), key=lambda kv: kv[1], reverse=True)[:2]
        chosen = dict(top2)

    # Normalize weights cleanly
    tot = sum(chosen.values())
    if tot > 0:
        chosen = {k: round(v / tot, 3) for k, v in chosen.items()}

    return chosen, {
        "mode": decision.mode,
        "route_ms": decision.route_ms,
        "active_lobes": [{"book_id": k, "weight": v} for k, v in chosen.items()],
        "pinned": [p for p in pinned if p in chosen],
    }


def _split_thinking(raw: str) -> tuple[str, str]:
    """Separate optional <think>...</think> reasoning from final answer content."""
    if "</think>" in raw:
        idx = raw.rfind("</think>")
        think_part = raw[:idx].replace("<think>", "").strip()
        ans_part = raw[idx + len("</think>") :].strip()
        return think_part, ans_part
    if "<think>" in raw:
        return "", raw.replace("<think>", "").strip()
    return "", raw.strip()


def _collapse_tool_path_factual_books(
    weights: dict[str, float],
    query: str,
    vault: Optional[ExactVault] = None,
    trained_ids: Optional[list[str]] = None,
) -> tuple[dict[str, float], Optional[str]]:
    """
    Tool/agent clients cannot use the multi-phase sequential DAG. Blending several factual
    books at 0.5/0.5 collapses recall (16.7% vs 100% at 1.0), so keep ONLY the single best
    factual shard at full 1.0 weight (plus any non-book skill adapters).

    The best shard is chosen by fast CPU FTS5 hit counts from ExactVault (if available), so
    e.g. 'Isaiah 14' / 'Lucifer' -> kjv_04_prophets, 'Job' -> kjv_03_wisdom, and
    'Nehushtan' / 'Hezekiah' -> kjv_02_historical instead of an arbitrary score tie-break.
    Fail-safe: falls back to the highest router weight if vault/db is unavailable.
    """
    if not weights:
        return weights, None
    facts = [(b, float(w)) for b, w in weights.items() if str(b).startswith(FACTUAL_SHARD_PREFIXES)]
    if len(facts) < 2:
        return weights, None
    fact_ids = [b for b, _ in facts]
    candidate_ids = list(fact_ids)
    families = {factual_shard_family(b) for b in fact_ids}
    if vault is not None and len(families) == 1 and trained_ids:
        candidate_ids = sibling_factual_shards(list(trained_ids), fact_ids)
    best = vault_guided_best_shard(vault, query, candidate_ids, weights=weights)
    if not best:
        best = max(facts, key=lambda kv: kv[1])[0]
    collapsed: dict[str, float] = {
        b: w for b, w in weights.items() if not str(b).startswith(FACTUAL_SHARD_PREFIXES)
    }
    collapsed[best] = 1.0
    if set(collapsed.keys()) == {best}:
        collapsed = {best: 1.0}
    return collapsed, best


TURN_LOG_REQUIRED_FIELDS: tuple[str, ...] = (
    "query",
    "routed_lobes",
    "active_weights",
    "swap_ms",
    "prefill_toks",
    "total_prompt_toks",
    "kv_hit",
    "gen_toks",
    "tok_per_s",
    "finish_reason",
    "tool_calls_count",
    "rag_hits",
)


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _live_trace_path() -> Path:
    return DATA_DIR / "traces" / "live_execution.jsonl"


def _append_turn_log(record: dict[str, Any]) -> Optional[dict[str, Any]]:
    try:
        p = _live_trace_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record
    except Exception:
        return None


def build_turn_log(
    *,
    query: Any = "",
    routed_lobes: Optional[list[str]] = None,
    active_weights: Optional[dict[str, Any]] = None,
    swap_ms: Any = None,
    swap_info: Optional[dict[str, Any]] = None,
    prefill_toks: Any = 0,
    total_prompt_toks: Any = 0,
    kv_hit: Any = False,
    gen_toks: Any = 0,
    tok_per_s: Any = 0.0,
    finish_reason: Any = "stop",
    tool_calls_count: Any = 0,
    rag_hits: Any = 0,
    elapsed_s: Any = 0.0,
    route_meta: Optional[dict[str, Any]] = None,
    execution_mode: Any = "",
    mode_reason: Any = "",
    model: Any = "",
    stream: Any = False,
    citations: Optional[list[Any]] = None,
    phases: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """
    Build a complete, legacy-compatible structured turn record for live_execution.jsonl.
    Safe if any optional field is missing/None/malformed (never raises).
    """
    swap_info_d = swap_info if isinstance(swap_info, dict) else {}
    route_meta_d = route_meta if isinstance(route_meta, dict) else {}
    weights_in = active_weights if isinstance(active_weights, dict) else {}
    clean_weights: dict[str, float] = {}
    for k, v in weights_in.items():
        try:
            clean_weights[str(k)] = round(float(v), 4)
        except (TypeError, ValueError):
            continue

    if isinstance(routed_lobes, (list, tuple, set)):
        clean_routed = [str(x) for x in routed_lobes if x]
    else:
        clean_routed = []
    if not clean_routed and isinstance(route_meta_d.get("active_lobes"), list):
        clean_routed = [
            str(a.get("book_id"))
            for a in route_meta_d["active_lobes"]
            if isinstance(a, dict) and a.get("book_id")
        ]
    if not clean_routed:
        clean_routed = list(clean_weights.keys())

    swap_val = _coerce_float(swap_ms if swap_ms is not None else swap_info_d.get("swap_ms", 0.0))
    prefill = _coerce_int(prefill_toks)
    total_prompt = _coerce_int(total_prompt_toks) or prefill
    gen = _coerce_int(gen_toks)
    tps = round(_coerce_float(tok_per_s), 1)
    elapsed = round(_coerce_float(elapsed_s), 2)
    rag = _coerce_int(rag_hits)
    finish = str(finish_reason or "stop")
    tools_count = _coerce_int(tool_calls_count)

    adapters_pulled: list[dict[str, Any]] = []
    ad_meta = None
    try:
        from .execution_trace import _adapter_file_meta

        ad_meta = _adapter_file_meta
    except Exception:
        ad_meta = None
    route_by_id = {
        str(a.get("book_id")): a
        for a in (route_meta_d.get("active_lobes") or [])
        if isinstance(a, dict) and a.get("book_id")
    }
    for bid, w in clean_weights.items():
        meta = {"format": "NONE", "size_mb": 0.0, "lobe_class": "factual_book"}
        if ad_meta is not None:
            try:
                meta.update(ad_meta(bid) or {})
            except Exception as exc:
                print(f"[LM-GATEWAY] adapter file metadata unavailable for {bid}: {exc}", flush=True)
        ra = route_by_id.get(bid) or {}
        adapters_pulled.append(
            {
                "lobe_id": bid,
                "title": str(ra.get("title") or bid),
                "lobe_class": meta.get("lobe_class", "factual_book"),
                "format": meta.get("format", "NONE"),
                "size_mb": meta.get("size_mb", 0.0),
                "weight": round(w, 3),
                "router_score": ra.get("score"),
                "router_reasons": ra.get("reasons") or [],
            }
        )

    vault_passages: list[dict[str, Any]] = []
    for c in citations or []:
        try:
            if isinstance(c, dict):
                text = str(c.get("text") or "")
                vault_passages.append(
                    {
                        "book_id": c.get("book_id"),
                        "title": c.get("book_title") or c.get("title") or c.get("book_id"),
                        "citation": c.get("citation") or "",
                        "score": round(_coerce_float(c.get("score", 0.0)), 3),
                        "preview": text[:180].replace("\n", " "),
                    }
                )
            else:
                text = str(getattr(c, "text", "") or "")
                cit_attr = getattr(c, "citation", "")
                cit = cit_attr() if callable(cit_attr) else cit_attr
                vault_passages.append(
                    {
                        "book_id": getattr(c, "book_id", None),
                        "title": getattr(c, "book_title", None) or getattr(c, "book_id", None),
                        "citation": str(cit or ""),
                        "score": round(_coerce_float(getattr(c, "score", 0.0)), 3),
                        "preview": text[:180].replace("\n", " "),
                    }
                )
        except Exception:
            continue

    phases_list = phases if isinstance(phases, list) else []
    record: dict[str, Any] = {
        "trace_id": uuid.uuid4().hex[:10],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "query": str(query or "")[:400],
        "model": str(model or ""),
        "stream": bool(stream),
        # Canonical structured turn fields
        "routed_lobes": clean_routed,
        "active_weights": clean_weights,
        "swap_ms": round(swap_val, 2),
        "prefill_toks": prefill,
        "total_prompt_toks": total_prompt,
        "kv_hit": bool(kv_hit),
        "gen_toks": gen,
        "tok_per_s": tps,
        "finish_reason": finish,
        "tool_calls_count": tools_count,
        "rag_hits": rag,
        # Legacy-compatible sections (same shape as execution_trace.build_execution_trace)
        "rag_mode": "weights_plus_vault" if rag > 0 else "no_rag_pure_weights",
        "router": {
            "route_ms": _coerce_float(route_meta_d.get("route_ms", 0.0)),
            "execution_mode": str(execution_mode or ""),
            "mode_reason": str(mode_reason or ""),
            "top_candidates": [
                {
                    "lobe_id": c.get("book_id"),
                    "state": c.get("state"),
                    "score": c.get("total_score"),
                    "title_score": c.get("title_score"),
                    "entity_score": c.get("entity_score"),
                    "semantic_score": c.get("semantic_score"),
                    "reasons": c.get("reasons") or [],
                }
                for c in (route_meta_d.get("all_candidates") or [])[:5]
                if isinstance(c, dict)
            ],
        },
        "adapters_pulled": adapters_pulled,
        "gpu_activation": {
            "swap_ms": round(swap_val, 2),
            "adapted_layers": 0,
            "total_layers": 0,
            "frozen_ssm_layers": 0,
            "cache_hit": bool(swap_info_d.get("cache_hit", False)),
        },
        "vault_reads": {
            "enabled": rag > 0,
            "vault_ms": 0.0,
            "passages_read": len(vault_passages) or rag,
            "summary": (
                "0 passages read (NO RAG — answered purely from model + LoRA weights)"
                if rag == 0
                else f"Read {rag} lossless vault passage(s)"
            ),
            "passages": vault_passages,
        },
        "phases": phases_list,
        "totals": {
            "elapsed_s": elapsed,
            "tokens": gen,
            "tok_per_s": tps,
            "swap_ms": round(swap_val, 2),
        },
    }
    return record


def _log_turn(**kwargs: Any) -> Optional[dict[str, Any]]:
    try:
        return _append_turn_log(build_turn_log(**kwargs))
    except Exception:
        return None


class ChatCompletionsReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "living-mind-auto"
    messages: list[dict[str, Any]]
    tools: Optional[list[dict[str, Any]]] = None
    temperature: Optional[float] = 0.25
    max_tokens: Optional[int] = 4096
    stream: bool = False
    reasoning_effort: Optional[str] = None


class CompareReq(BaseModel):
    question: str
    max_tokens: int = 380
    temperature: float = 0.2
    enable_thinking: bool = True
    max_think_tokens: int = 220



# ---------------------------------------------------------------------------
# Hybrid prefix-cache helpers (Qwen4 GatedDeltaNet ArraysCache-safe)
# ---------------------------------------------------------------------------

STATIC_CKPT_MAX = 2
STATIC_PREFIX_MIN_TOKENS = 256


def _deepcopy_tree(obj: Any) -> Any:
    """Deep-copy cache state trees, copying mx.array / numpy tensors."""
    import copy as _copy

    if obj is None:
        return None
    # mlx arrays
    if hasattr(obj, "dtype") and hasattr(obj, "shape") and type(obj).__module__.startswith("mlx"):
        import mlx.core as mx

        return mx.array(obj)
    # numpy arrays
    try:
        import numpy as np

        if isinstance(obj, np.ndarray):
            return obj.copy()
    except Exception:
        pass
    if isinstance(obj, (list, tuple)):
        return type(obj)(_deepcopy_tree(x) for x in obj)
    if isinstance(obj, dict):
        return {k: _deepcopy_tree(v) for k, v in obj.items()}
    return _copy.deepcopy(obj)


def _collect_leaves(obj: Any, out: list[Any]) -> None:
    if obj is None:
        return
    if hasattr(obj, "dtype") and hasattr(obj, "shape"):
        out.append(obj)
        return
    if isinstance(obj, (list, tuple)):
        for x in obj:
            _collect_leaves(x, out)
        return
    if isinstance(obj, dict):
        for x in obj.values():
            _collect_leaves(x, out)


def _cache_state_leaves(cache: list[Any]) -> list[Any]:
    leaves: list[Any] = []
    for layer in cache or []:
        st = getattr(layer, "state", None)
        if st is not None:
            _collect_leaves(st, leaves)
    return leaves


def _deepcopy_cache(cache: list[Any]) -> list[Any]:
    """Deep-copy a prompt cache so frozen checkpoints are never mutated in place."""
    import copy as _copy

    out: list[Any] = []
    for layer in cache or []:
        layer_copy = _copy.copy(layer)
        if hasattr(layer, "state"):
            try:
                layer_copy.state = _deepcopy_tree(layer.state)
            except Exception:
                # Best-effort fallback: preserve copied object if state setter unavailable.
                pass
        # Copy common metadata/offset attrs when present.
        for attr in ("offset", "_offset", "step", "cur_idx"):
            if hasattr(layer, attr):
                try:
                    setattr(layer_copy, attr, _copy.deepcopy(getattr(layer, attr)))
                except Exception:
                    pass
        out.append(layer_copy)
    return out


def _eval_cache(cache: list[Any]) -> None:
    try:
        import mlx.core as mx

        leaves = _cache_state_leaves(cache)
        if leaves:
            mx.eval(*leaves)
    except Exception:
        # Cache may be mock/non-mlx in tests; eval is best-effort.
        pass


def _find_marker_token_index(full_tokens: list[int], tokenizer: Any, marker: str) -> Optional[int]:
    """Find token subsequence for marker in full_tokens."""
    candidates: list[list[int]] = []
    for m in (marker, "\n" + marker):
        try:
            ids = tokenizer.encode(m, add_special_tokens=False)
        except TypeError:
            try:
                ids = tokenizer.encode(m)
            except Exception:
                ids = []
        except Exception:
            ids = []
        if ids:
            candidates.append(list(ids))
    # prefer longest marker match
    candidates.sort(key=len, reverse=True)
    for ids in candidates:
        n = len(ids)
        if n == 0 or n > len(full_tokens):
            continue
        # find first occurrence
        limit = len(full_tokens) - n + 1
        for i in range(limit):
            if full_tokens[i : i + n] == ids:
                return i
    return None


def _find_static_prefix_boundary(full_tokens: list[int], tokenizer: Any, prompt: str = "") -> int:
    """
    Return token index where static system/tools prefix ends.
    Prefers markers that move across turns (time/runtime context), then first user turn.
    Ensures >= STATIC_PREFIX_MIN_TOKENS tokens in static prefix.
    """
    # Prefer explicit dynamic-context markers if present in system content.
    for marker in ("<time-context>", "<runtime-context>"):
        idx = _find_marker_token_index(full_tokens, tokenizer, marker)
        if idx is not None and idx >= STATIC_PREFIX_MIN_TOKENS and idx < len(full_tokens) - 1:
            return idx

    # Fallback: first user turn marker.
    for marker in ("<|im_start|>user", "<|start_header_id|>user<|header_end|>", "User:", "\nuser\n"):
        idx = _find_marker_token_index(full_tokens, tokenizer, marker)
        if idx is not None and idx >= STATIC_PREFIX_MIN_TOKENS and idx < len(full_tokens) - 1:
            return idx

    # Text fallback (when tokenizer marker matching is tricky): locate in prompt then encode prefix.
    if prompt:
        for marker in ("<time-context>", "<runtime-context>", "<|im_start|>user"):
            pos = prompt.find(marker)
            if pos > 0:
                prefix_text = prompt[:pos]
                try:
                    prefix_tokens = tokenizer.encode(prefix_text)
                except Exception:
                    prefix_tokens = []
                idx = len(prefix_tokens)
                if idx >= STATIC_PREFIX_MIN_TOKENS and idx < len(full_tokens) - 1:
                    # only trust if prefix tokens align with full tokens
                    if full_tokens[:idx] == list(prefix_tokens):
                        return idx
    return 0


def _static_ckpt_key(sig: tuple, prefix_tokens: list[int]) -> tuple:
    return (tuple(sig), tuple(prefix_tokens))


def _get_static_ckpt(kv_state: dict[str, Any], sig: tuple, prefix_tokens: list[int]) -> Optional[dict[str, Any]]:
    key = _static_ckpt_key(sig, prefix_tokens)
    for entry in kv_state.get("static_ckpts", []) or []:
        if entry.get("key") == key:
            return entry
    return None


def _store_static_ckpt(kv_state: dict[str, Any], sig: tuple, prefix_tokens: list[int], cache: list[Any]) -> None:
    key = _static_ckpt_key(sig, prefix_tokens)
    ckpts = [e for e in (kv_state.get("static_ckpts") or []) if e.get("key") != key]
    ckpts.append(
        {
            "key": key,
            "sig": tuple(sig),
            "tokens": list(prefix_tokens),
            "cache": _deepcopy_cache(cache),
        }
    )
    if len(ckpts) > STATIC_CKPT_MAX:
        ckpts = ckpts[-STATIC_CKPT_MAX:]
    kv_state["static_ckpts"] = ckpts


def _prefill_cache_prefix(model: Any, cache: list[Any], prefix_tokens: list[int]) -> None:
    """Prefill static prefix tokens into cache (no generation)."""
    if not prefix_tokens:
        return
    import mlx.core as mx

    chunk_size = 512
    for start in range(0, len(prefix_tokens), chunk_size):
        chunk = prefix_tokens[start : start + chunk_size]
        model(mx.array([chunk]), cache=cache)
        _eval_cache(cache)
    _eval_cache(cache)


def prepare_prompt_and_cache(
    model: Any,
    tokenizer: Any,
    prompt: str,
    sig: tuple,
    kv_state: dict[str, Any],
) -> tuple[list[int], list[Any], list[int], bool, str]:
    """
    Prepare prompt tokens + prompt_cache with hybrid-safe static-prefix checkpoint reuse.

    Returns: (prompt_tokens, prompt_cache, full_tokens, kv_hit, hit_type)
    hit_type: exact_ext | static_ckpt | trimmed | miss
    """
    from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache

    full_tokens = tokenizer.encode(prompt)
    cached_tokens = kv_state.get("tokens") or []
    cache_obj = kv_state.get("cache")
    hit_type = "miss"
    prompt_tokens = full_tokens
    out_cache = None
    kv_hit = False

    if cache_obj is not None and kv_state.get("sig") == sig and len(cached_tokens) > 0 and len(full_tokens) > 1:
        max_lcp = min(len(cached_tokens), len(full_tokens) - 1)
        lcp = 0
        while lcp < max_lcp and cached_tokens[lcp] == full_tokens[lcp]:
            lcp += 1

        if lcp == len(cached_tokens):
            # Exact multi-turn extension: keep live cache.
            prompt_tokens = full_tokens[lcp:]
            out_cache = cache_obj
            kv_hit = True
            hit_type = "exact_ext"
        elif lcp >= 128 and can_trim_prompt_cache(cache_obj):
            # Trimmable shared prefix (KVCache-only models).
            trim_prompt_cache(cache_obj, len(cached_tokens) - lcp)
            prompt_tokens = full_tokens[lcp:]
            out_cache = cache_obj
            kv_hit = True
            hit_type = "trimmed"

    # Hybrid/non-trimmable fallback: reuse frozen static system/tools prefix checkpoint.
    if not kv_hit:
        boundary = _find_static_prefix_boundary(full_tokens, tokenizer, prompt)
        if boundary >= STATIC_PREFIX_MIN_TOKENS and boundary < len(full_tokens) - 1:
            prefix_tokens = full_tokens[:boundary]
            entry = _get_static_ckpt(kv_state, sig, prefix_tokens)
            if entry is not None:
                out_cache = _deepcopy_cache(entry["cache"])
                prompt_tokens = full_tokens[boundary:]
                kv_hit = True
                hit_type = "static_ckpt"
            else:
                fresh_cache = make_prompt_cache(model)
                _prefill_cache_prefix(model, fresh_cache, prefix_tokens)
                _store_static_ckpt(kv_state, sig, prefix_tokens, fresh_cache)
                out_cache = _deepcopy_cache(fresh_cache)
                prompt_tokens = full_tokens[boundary:]
                kv_hit = True
                hit_type = "static_ckpt"
        else:
            out_cache = make_prompt_cache(model)
            prompt_tokens = full_tokens
            kv_hit = False
            hit_type = "miss"

    cached_n = len(cached_tokens) if cached_tokens else 0
    print(
        f"[LM-KV-CACHE] hit_type={hit_type} kv_hit={kv_hit} cached_tokens={cached_n} "
        f"prefix_tokens={len(full_tokens) - len(prompt_tokens)} suffix_tokens={len(prompt_tokens)} total_tokens={len(full_tokens)}",
        flush=True,
    )
    return prompt_tokens, out_cache, full_tokens, kv_hit, hit_type


def create_openai_app(model_id: Optional[str] = None) -> FastAPI:
    app = FastAPI(
        title="Living Mind V3 — OpenAI-Compatible Live Cartridge Gateway (MLX)",
        version="0.3.0",
    )
    vault = ExactVault()
    router = GuardedLobeRouter(vault)
    resolved_model = model_id or os.environ.get("LIVING_MIND_MODEL", DEFAULT_MODEL_ID)
    brain = LivingBrain(resolved_model)

    # Prefix KV Cache for fast multi-turn & tool-call round-trips (cuts 15K-token DSH prefill from 50s -> <1s!)
    # Stores (active_signature, prompt_token_ids, prompt_cache). Invalidated automatically whenever weights change.
    kv_state: dict[str, Any] = {"sig": None, "tokens": [], "cache": None}

    @app.get("/health")
    @app.get("/api/health")
    def health():
        return {
            "ok": True,
            "mode": "mlx_live_cartridge_gateway",
            "model_id": resolved_model,
            "data_dir": str(DATA_DIR),
            "sealed_lobes": len(router.available_trained_lobes()),
            "brain": brain.status(),
        }

    @app.get("/api/traces/live")
    def api_live_traces(limit: int = 25):
        return {"traces": read_recent_traces(limit=max(1, min(limit, 100)))}

    @app.get("/v1/models")
    def list_models():
        models = list(AVAILABLE_MODELS)
        for bid, info in sorted(router.available_trained_lobes().items()):
            models.append(
                {
                    "id": f"living-mind:{bid}",
                    "object": "model",
                    "created": 1767052800,
                    "owned_by": "living-mind-cartridge",
                    "description": f"Pinned {info.get('adapter_size_mb', 0)} MB cartridge: {info.get('title', bid)}",
                }
            )
        return {"object": "list", "data": models}

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionsReq):
        msgs = _normalize_messages(req.messages)
        query = _latest_user_query(msgs)
        weights, route_meta = _resolve_weights_for_request(req.model, query, router)

        # Optional Vault RAG ONLY when user explicitly chose `living-mind-auto-rag`
        vault_hits_used = 0
        if req.model == "living-mind-auto-rag" and query:
            bids = list(weights.keys()) or None
            hits, v_ms = vault.search(query, book_ids=bids, top_k=3)
            if hits:
                vault_hits_used = len(hits)
                ctx_block = "\n\n".join(
                    f"[{h.book_title} · {h.chapter_title}]\n{h.text}" for h in hits
                )
                rag_note = (
                    "Verified exact excerpts from Living Mind's 100% Lossless Vault "
                    "(use these for verbatim quotes and exact details):\n\n" + ctx_block
                )
                msgs = [{"role": "system", "content": rag_note}, *msgs]

        effort = (req.reasoning_effort or "low").lower()
        enable_thinking = effort not in ("off", "none", "false", "0")
        max_tokens = max(64, min(int(req.max_tokens or 4096), 8192))
        temp = float(req.temperature if req.temperature is not None else 0.25)
        max_think = 240 if effort == "low" else (600 if effort == "medium" else None)

        comp_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        # Two-Hat Society Mode (`living-mind-two-hat`):
        #   Hat 1: Fast Specialist Cartridge solves concisely
        #   Hat 2: 9 ms swap to ~0.9 MB Rank-4 Critic (`critic_stem_steps` or `critic_concise_reasoning`)
        #   If Critic outputs `Verdict: ERROR` -> Hat 1 performs a surgical fix!
        if req.model == "living-mind-two-hat":
            from .cartridge_codec import has_sealed_adapter

            draft_res = brain.generate_text(
                messages=msgs,
                lobe_weights=weights,
                max_tokens=min(max_tokens, 900),
                temp=temp,
                enable_thinking=enable_thinking,
                strip_thinking=False,
                max_think_tokens=max_think or 220,
            )
            draft_think, draft_ans = _split_thinking(draft_res["text"])
            critic_id = (
                "critic_stem_steps"
                if has_sealed_adapter(LOBES_DIR / "critic_stem_steps")
                else ("critic_concise_reasoning" if has_sealed_adapter(LOBES_DIR / "critic_concise_reasoning") else None)
            )
            critic_verdict = "SKIPPED"
            final_ans = draft_ans
            final_think = draft_think
            two_hat_tokens = _coerce_int(draft_res.get("tokens", 0))
            two_hat_swap_ms = _coerce_float((draft_res.get("swap_info") or {}).get("swap_ms", 0.0))
            two_hat_elapsed = _coerce_float(draft_res.get("elapsed_s", 0.0))
            if critic_id and query:
                c_msgs = [
                    {
                        "role": "system",
                        "content": "You are a strict technical critic. Audit the candidate answer for factual, mathematical, or coding errors. End strictly with `Verdict: VALID` or `Verdict: ERROR: <brief exact issue>`.",
                    },
                    {
                        "role": "user",
                        "content": f"Question:\n{query[:1200]}\n\nCandidate Answer:\n{draft_ans[:1500]}",
                    },
                ]
                c_res = brain.generate_text(
                    messages=c_msgs,
                    lobe_weights={critic_id: 1.0},
                    max_tokens=200,
                    temp=0.05,
                    enable_thinking=True,
                    strip_thinking=True,
                    max_think_tokens=100,
                )
                c_txt = c_res["text"]
                two_hat_tokens += _coerce_int(c_res.get("tokens", 0))
                two_hat_swap_ms += _coerce_float((c_res.get("swap_info") or {}).get("swap_ms", 0.0))
                two_hat_elapsed += _coerce_float(c_res.get("elapsed_s", 0.0))
                if "VERDICT: ERROR" in c_txt.upper():
                    critic_verdict = f"ERROR ({c_txt[:140]})"
                    rev_msgs = [
                        *msgs,
                        {"role": "assistant", "content": draft_ans},
                        {
                            "role": "user",
                            "content": f"Independent critic caught a specific issue:\n{c_txt[:400]}\n\nProvide a corrected, clean final answer.",
                        },
                    ]
                    rev_res = brain.generate_text(
                        messages=rev_msgs,
                        lobe_weights=weights,
                        max_tokens=min(max_tokens, 900),
                        temp=0.1,
                        enable_thinking=True,
                        strip_thinking=False,
                        max_think_tokens=200,
                    )
                    two_hat_tokens += _coerce_int(rev_res.get("tokens", 0))
                    two_hat_swap_ms += _coerce_float((rev_res.get("swap_info") or {}).get("swap_ms", 0.0))
                    two_hat_elapsed += _coerce_float(rev_res.get("elapsed_s", 0.0))
                    r_think, r_ans = _split_thinking(rev_res["text"])
                    if r_ans.strip():
                        final_ans = r_ans
                        final_think = f"[Two-Hat Revised after {critic_id}: {critic_verdict}]\n{r_think}"
                else:
                    critic_verdict = "VALID"
                    final_think = f"[Two-Hat Verified VALID by {critic_id}]\n{draft_think}"

            print(
                f"[LM-TWO-HAT] weights={weights or 'BASE'} | critic={critic_id} -> {critic_verdict}",
                flush=True,
            )
            _log_turn(
                query=query or "(continuation)",
                routed_lobes=list(weights.keys()),
                active_weights=weights,
                swap_ms=two_hat_swap_ms,
                prefill_toks=0,
                total_prompt_toks=0,
                kv_hit=False,
                gen_toks=two_hat_tokens,
                tok_per_s=round(two_hat_tokens / max(two_hat_elapsed, 1e-4), 1),
                finish_reason="stop",
                tool_calls_count=0,
                rag_hits=vault_hits_used,
                elapsed_s=two_hat_elapsed,
                route_meta=route_meta,
                execution_mode="two_hat",
                mode_reason=f"Two-Hat critic={critic_id} verdict={critic_verdict}",
                model=req.model,
                stream=bool(req.stream),
            )
            if not req.stream:
                msg_obj: dict[str, Any] = {"role": "assistant", "content": final_ans}
                if final_think:
                    msg_obj["reasoning_content"] = final_think
                return {
                    "id": comp_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "message": msg_obj, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": draft_res["tokens"], "total_tokens": draft_res["tokens"]},
                    "living_mind": {"active_weights": weights, "critic": critic_id, "critic_verdict": critic_verdict},
                }

            def two_hat_stream() -> Iterator[str]:
                yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
                if final_think:
                    yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'reasoning_content': final_think}, 'finish_reason': None}]})}\n\n"
                yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'content': final_ans}, 'finish_reason': None}]})}\n\n"
                yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(two_hat_stream(), media_type="text/event-stream")

        # V5.5 Multi-Phase 1.0 Sequential Hybrid DAG when >=2 competing factual books or mixed book+skill routed
        # (prevents SwiGLU 50/50 factual collapse on OpenAI API clients like DeepSeek Harness, Cursor, Open WebUI!)
        if req.tools and len(weights) >= 2:
            # Tool/agent clients can't use the multi-phase DAG. Blending several factual books at 0.5/0.5
            # collapses recall (16.7% vs 100% at 1.0), so keep ONLY the single best factual book at full weight
            # (plus any non-book skill adapters), chosen with vault-guided FTS5 hit counts when available.
            _, disabled_hub = _load_hub_pins_and_disabled()
            enabled_trained_ids = [
                tid for tid in router.available_trained_lobes().keys() if tid not in disabled_hub
            ]
            collapsed_weights, best = _collapse_tool_path_factual_books(
                weights,
                query,
                vault=vault,
                trained_ids=enabled_trained_ids,
            )
            if best:
                weights = collapsed_weights
                print(f"[LM-GATEWAY] tool-path collapsed factual books -> {best} @1.0", flush=True)
        routed_list = [
            {"book_id": bid, "title": router.available_trained_lobes().get(bid, {}).get("title", bid), "weight": w}
            for bid, w in weights.items()
        ]
        exec_mode, mode_reason = choose_execution_mode(routed_list)
        if (
            exec_mode == "multiphase_sequential"
            and req.model in ("living-mind-auto", "living-mind-auto-rag")
            and not req.tools
            and query
        ):
            hyb_out = brain.generate_hybrid(
                user_query=query,
                active_lobes=routed_list,
                max_tokens=max_tokens,
                temp=temp,
                enable_thinking=enable_thinking,
                max_think_tokens=max_think,
            )
            hyb_swap_info = hyb_out.get("swap_info") or {}
            _log_turn(
                query=query[:400],
                routed_lobes=[str(b) for b in weights.keys()],
                active_weights=weights,
                swap_ms=hyb_swap_info.get("swap_ms", 0.0),
                swap_info=hyb_swap_info,
                prefill_toks=0,
                total_prompt_toks=0,
                kv_hit=False,
                gen_toks=hyb_out.get("tokens", 0),
                tok_per_s=hyb_out.get("tok_per_s", 0.0),
                finish_reason="stop",
                tool_calls_count=0,
                rag_hits=vault_hits_used,
                elapsed_s=hyb_out.get("elapsed_s", 0.0),
                route_meta=route_meta,
                execution_mode=exec_mode,
                mode_reason=mode_reason,
                model=req.model,
                stream=bool(req.stream),
                phases=hyb_out.get("phases") or [],
            )
            hyb_txt = hyb_out.get("text", "")
            if not req.stream:
                return {
                    "id": comp_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": hyb_txt}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": hyb_out.get("tokens", 0), "total_tokens": hyb_out.get("tokens", 0)},
                    "living_mind": {"execution_mode": exec_mode, "phases": hyb_out.get("phases", []), "swap_info": hyb_out.get("swap_info", {})},
                }

            def hyb_stream() -> Iterator[str]:
                yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
                yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'content': hyb_txt}, 'finish_reason': None}]})}\n\n"
                yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(hyb_stream(), media_type="text/event-stream")

        if not req.stream:
            from mlx_lm import generate
            from mlx_lm.sample_utils import make_logits_processors, make_sampler

            with brain._lock:
                model, tokenizer = brain.ensure_loaded()
                swap_info = brain.activate_lobes(weights)
                prompt = _build_prompt_with_tools(tokenizer, msgs, req.tools, enable_thinking)
                prompt_toks = len(tokenizer.encode(prompt))
                sampler = make_sampler(temp=temp, top_p=0.9)
                logits_processors = make_logits_processors(repetition_penalty=1.12, repetition_context_size=32)
                t0 = time.perf_counter()
                raw_out = generate(
                    model,
                    tokenizer,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    logits_processors=logits_processors,
                    verbose=False,
                )
                elapsed = max(time.perf_counter() - t0, 1e-4)
                approx_toks = len(tokenizer.encode(raw_out)) if raw_out else 0
                tok_per_s = round(approx_toks / elapsed, 1)

            cleaned_full = clean_model_output(raw_out, keep_thinking=True)
            think_txt, ans_raw = _split_thinking(cleaned_full)
            ans_txt, tool_calls = _extract_tool_calls(ans_raw)
            swap_ms = swap_info.get("swap_ms", 0.0)
            print(
                f"[LM-GATEWAY] model={req.model} | swap={swap_ms}ms | "
                f"weights={weights or 'BASE'} | rag_hits={vault_hits_used} | tools={len(tool_calls)} | {tok_per_s} tok/s",
                flush=True,
            )
            msg_obj: dict[str, Any] = {"role": "assistant", "content": ans_txt if (ans_txt or not tool_calls) else None}
            if think_txt:
                msg_obj["reasoning_content"] = think_txt
            if tool_calls:
                msg_obj["tool_calls"] = tool_calls
            finish_reason = "tool_calls" if tool_calls else "stop"
            _log_turn(
                query=query or "(continuation)",
                routed_lobes=list(weights.keys()),
                active_weights=weights,
                swap_ms=swap_ms,
                swap_info=swap_info,
                prefill_toks=prompt_toks,
                total_prompt_toks=prompt_toks,
                kv_hit=False,
                gen_toks=approx_toks,
                tok_per_s=tok_per_s,
                finish_reason=finish_reason,
                tool_calls_count=len(tool_calls),
                rag_hits=vault_hits_used,
                elapsed_s=elapsed,
                route_meta=route_meta,
                execution_mode=exec_mode,
                mode_reason=mode_reason,
                model=req.model,
                stream=False,
            )
            return {
                "id": comp_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": approx_toks,
                    "total_tokens": approx_toks,
                },
                "living_mind": {
                    "active_weights": weights,
                    "swap_info": swap_info,
                    "route": route_meta,
                    "vault_hits_used": vault_hits_used,
                    "tok_per_s": tok_per_s,
                },
            }

        # Streaming SSE path (required by DeepSeek Harness UI — supports <think>, Qwen 4 XML <tool_call>, & Prefix KV Cache!)
        def event_stream() -> Iterator[str]:
            from mlx_lm import stream_generate
            from mlx_lm.sample_utils import make_logits_processors, make_sampler

            with brain._lock:
                model, tokenizer = brain.ensure_loaded()
                swap_info = brain.activate_lobes(weights)
                sig = tuple(sorted((k, round(float(v), 4)) for k, v in weights.items()))
                prompt = _build_prompt_with_tools(tokenizer, msgs, req.tools, enable_thinking)
                prompt_tokens, p_cache, full_prompt_tokens, kv_hit, hit_type = prepare_prompt_and_cache(
                    model, tokenizer, prompt, sig, kv_state
                )
                sampler = make_sampler(temp=temp, top_p=0.9)
                logits_processors = make_logits_processors(repetition_penalty=1.12, repetition_context_size=32)

                t0 = time.perf_counter()
                print(
                    f"[LM-GATEWAY STREAM] model={req.model} | swap={swap_info.get('swap_ms')}ms | "
                    f"weights={weights or 'BASE'} | hit_type={hit_type} kv_hit={kv_hit} "
                    f"(prefill={len(prompt_tokens)}/{len(full_prompt_tokens)} toks) | rag_hits={vault_hits_used}",
                    flush=True,
                )

                first_chunk = {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(first_chunk)}\n\n"

                in_think = enable_thinking
                in_tool = False
                buf = ""
                tool_buf = ""
                tok_count = 0
                generated_token_ids: list[int] = []
                emitted_tools = False
                tool_call_index = 0
                for resp in stream_generate(
                    model,
                    tokenizer,
                    prompt=prompt_tokens,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    logits_processors=logits_processors,
                    prompt_cache=p_cache,
                ):
                    if getattr(resp, "token", None) is not None:
                        generated_token_ids.append(int(resp.token))
                    piece = resp.text
                    if not piece:
                        continue
                    tok_count += 1
                    buf += piece

                    if in_think:
                        if "</think>" in buf:
                            before, after = buf.split("</think>", 1)
                            before_clean = before.replace("<think>", "")
                            if before_clean:
                                yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'reasoning_content': before_clean}, 'finish_reason': None}]})}\n\n"
                            in_think = False
                            buf = after
                            # Immediately inspect `after` in case `<tool_call>` started in the same chunk!
                            if "<tool_call>" in buf:
                                pre_tc, rest_tc = buf.split("<tool_call>", 1)
                                if pre_tc.strip():
                                    yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'content': pre_tc}, 'finish_reason': None}]})}\n\n"
                                in_tool = True
                                tool_buf = "<tool_call>" + rest_tc
                                buf = ""
                        elif len(buf) > 12 and "<" not in buf[-9:]:
                            emit = buf.replace("<think>", "")
                            buf = ""
                            if emit:
                                yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'reasoning_content': emit}, 'finish_reason': None}]})}\n\n"
                        continue

                    if in_tool:
                        tool_buf += buf
                        buf = ""
                        if "</tool_call>" in tool_buf:
                            _, calls = _extract_tool_calls(tool_buf)
                            for tc in calls:
                                emitted_tools = True
                                delta_tc = {
                                    "index": tool_call_index,
                                    "id": tc["id"],
                                    "type": "function",
                                    "function": tc["function"],
                                }
                                tool_call_index += 1
                                yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'tool_calls': [delta_tc]}, 'finish_reason': None}]})}\n\n"
                            tool_buf = ""
                            in_tool = False
                        continue

                    if "<tool_call>" in buf:
                        before, rest = buf.split("<tool_call>", 1)
                        if before:
                            yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'content': before}, 'finish_reason': None}]})}\n\n"
                        in_tool = True
                        tool_buf = "<tool_call>" + rest
                        buf = ""
                        continue

                    if len(buf) > 14 and "<" not in buf[-12:]:
                        yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'content': buf}, 'finish_reason': None}]})}\n\n"
                        buf = ""

                # Flush any unclosed tool_buf or trailing buf
                if in_tool and tool_buf.strip():
                    _, calls = _extract_tool_calls(tool_buf + ("</tool_call>" if "</tool_call>" not in tool_buf else ""))
                    for tc in calls:
                        emitted_tools = True
                        yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': tool_call_index, 'id': tc['id'], 'type': 'function', 'function': tc['function']}]}, 'finish_reason': None}]})}\n\n"
                        tool_call_index += 1

                if buf.strip():
                    if "<tool_call>" in buf:
                        before, calls = _extract_tool_calls(buf)
                        if before:
                            yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'content': before}, 'finish_reason': None}]})}\n\n"
                        for tc in calls:
                            emitted_tools = True
                            yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': tool_call_index, 'id': tc['id'], 'type': 'function', 'function': tc['function']}]}, 'finish_reason': None}]})}\n\n"
                            tool_call_index += 1
                    else:
                        key = "reasoning_content" if in_think else "content"
                        yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {key: buf.replace('<think>', '')}, 'finish_reason': None}]})}\n\n"

                # Save updated KV prefix cache for fast next turn / tool result round-trip!
                kv_state["sig"] = sig
                kv_state["tokens"] = full_prompt_tokens + generated_token_ids
                kv_state["cache"] = p_cache

                elapsed = max(time.perf_counter() - t0, 1e-4)
                tok_per_s = round(tok_count / elapsed, 1)
                print(
                    f"[LM-GATEWAY DONE] {tok_count} toks in {elapsed:.1f}s ({tok_per_s:.1f} tok/s) | tool_calls={emitted_tools} ({tool_call_index})",
                    flush=True,
                )
                finish_reason = "tool_calls" if emitted_tools else ("length" if tok_count >= max_tokens else "stop")
                _log_turn(
                    query=query[:400] or "(continuation)",
                    routed_lobes=list(weights.keys()),
                    active_weights=weights,
                    swap_ms=swap_info.get("swap_ms", 0.0),
                    swap_info=swap_info,
                    prefill_toks=len(prompt_tokens),
                    total_prompt_toks=len(full_prompt_tokens),
                    kv_hit=bool(kv_hit),
                    gen_toks=tok_count,
                    tok_per_s=tok_per_s,
                    finish_reason=finish_reason,
                    tool_calls_count=tool_call_index,
                    rag_hits=vault_hits_used,
                    elapsed_s=elapsed,
                    route_meta=route_meta,
                    execution_mode=exec_mode,
                    mode_reason=mode_reason,
                    model=req.model,
                    stream=True,
                )
                done_chunk = {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                }
                yield f"data: {json.dumps(done_chunk)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/api/compare")
    def compare_three_way(req: CompareReq):
        """
        Instant 3-way side-by-side test on ONE question:
          1. Base Qwen 4 (0 cartridges, 0% RAG)
          2. Pure Swapped Cartridge Weights (0% RAG)
          3. Swapped Cartridge Weights + Lossless Vault RAG
        """
        weights, route_meta = _resolve_weights_for_request("living-mind-auto", req.question, router)
        base_msgs = [{"role": "user", "content": req.question}]

        r_base = brain.generate_text(
            messages=base_msgs,
            lobe_weights={},
            max_tokens=req.max_tokens,
            temp=req.temperature,
            enable_thinking=req.enable_thinking,
            strip_thinking=True,
            max_think_tokens=req.max_think_tokens,
        )
        r_weights = brain.generate_text(
            messages=base_msgs,
            lobe_weights=weights,
            max_tokens=req.max_tokens,
            temp=req.temperature,
            enable_thinking=req.enable_thinking,
            strip_thinking=True,
            max_think_tokens=req.max_think_tokens,
        )

        hits, vault_ms = vault.search(req.question, book_ids=list(weights.keys()) or None, top_k=3)
        ctx_block = "\n\n".join(f"[{h.book_title} · {h.chapter_title}]\n{h.text}" for h in hits)
        rag_msgs = [
            {"role": "system", "content": f"Verified exact excerpts from Living Mind's Lossless Vault:\n\n{ctx_block}"},
            {"role": "user", "content": req.question},
        ]
        r_both = brain.generate_text(
            messages=rag_msgs,
            lobe_weights=weights,
            max_tokens=req.max_tokens,
            temp=req.temperature,
            enable_thinking=req.enable_thinking,
            strip_thinking=True,
            max_think_tokens=req.max_think_tokens,
        )
        return {
            "question": req.question,
            "route": route_meta,
            "active_weights": weights,
            "vault_ms": vault_ms,
            "base_only": {"text": r_base["text"], "elapsed_s": r_base["elapsed_s"], "tok_per_s": r_base["tok_per_s"]},
            "pure_cartridge_weights": {
                "text": r_weights["text"],
                "elapsed_s": r_weights["elapsed_s"],
                "tok_per_s": r_weights["tok_per_s"],
                "swap_ms": r_weights["swap_info"].get("swap_ms"),
            },
            "weights_plus_vault_rag": {
                "text": r_both["text"],
                "elapsed_s": r_both["elapsed_s"],
                "tok_per_s": r_both["tok_per_s"],
                "vault_hits": len(hits),
            },
        }

    return app


app = create_openai_app()
