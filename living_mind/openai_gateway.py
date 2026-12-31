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
from .router import GuardedLobeRouter
from .vault import ExactVault

ensure_dirs()

BRIDGE_STATE_PATH = DATA_DIR / "dsh_bridge_state.json"

AVAILABLE_MODELS = [
    {
        "id": "living-mind-auto",
        "object": "model",
        "created": 1767052800,
        "owned_by": "living-mind-mlx",
        "description": "Auto-routes (~6 ms CPU) & hot-swaps 12.76 MB .safetensors cartridge weights live on GPU (~9 ms). 0% forced RAG.",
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
            name = str(m.get("name") or "tool")
            text = _flatten_content(m.get("content"))
            out.append({"role": "tool", "name": name, "content": text})
            continue
        if role not in ("system", "user", "assistant"):
            role = "user"
        text = _flatten_content(m.get("content"))
        msg: dict[str, Any] = {"role": role, "content": text}
        if role == "assistant" and isinstance(m.get("tool_calls"), list) and m["tool_calls"]:
            msg["tool_calls"] = m["tool_calls"]
        if text.strip() or role == "user" or "tool_calls" in msg:
            out.append(msg)
    return out


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _extract_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse Qwen <tool_call>{...}</tool_call> blocks into standard OpenAI tool_calls."""
    calls: list[dict[str, Any]] = []
    for m in _TOOL_CALL_RE.finditer(text):
        raw_json = m.group(1).strip()
        try:
            obj = json.loads(raw_json)
            name = str(obj.get("name") or "").strip()
            args = obj.get("arguments", {})
            if name:
                calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(args) if not isinstance(args, str) else args,
                        },
                    }
                )
        except Exception:
            continue
    cleaned = _TOOL_CALL_RE.sub("", text).strip()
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


def _latest_user_query(msgs: list[dict[str, str]]) -> str:
    for m in reversed(msgs):
        if m["role"] == "user" and m["content"].strip():
            return m["content"].strip()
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

    # Auto-route on CPU (~6 ms)
    decision = router.route(query, max_active=2)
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


class ChatCompletionsReq(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "living-mind-auto"
    messages: list[dict[str, Any]]
    tools: Optional[list[dict[str, Any]]] = None
    temperature: Optional[float] = 0.25
    max_tokens: Optional[int] = 1024
    stream: bool = False
    reasoning_effort: Optional[str] = None


class CompareReq(BaseModel):
    question: str
    max_tokens: int = 380
    temperature: float = 0.2
    enable_thinking: bool = True
    max_think_tokens: int = 220


def create_openai_app(model_id: Optional[str] = None) -> FastAPI:
    app = FastAPI(
        title="Living Mind V3 — OpenAI-Compatible Live Cartridge Gateway (MLX)",
        version="0.3.0",
    )
    vault = ExactVault()
    router = GuardedLobeRouter(vault)
    resolved_model = model_id or os.environ.get("LIVING_MIND_MODEL", DEFAULT_MODEL_ID)
    brain = LivingBrain(resolved_model)

    @app.get("/health")
    def health():
        return {
            "ok": True,
            "mode": "mlx_live_cartridge_gateway",
            "model_id": resolved_model,
            "data_dir": str(DATA_DIR),
            "sealed_lobes": len(router.available_trained_lobes()),
            "brain": brain.status(),
        }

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
        max_tokens = max(64, min(int(req.max_tokens or 1024), 4096))
        temp = float(req.temperature if req.temperature is not None else 0.25)
        max_think = 240 if effort == "low" else (600 if effort == "medium" else None)

        comp_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not req.stream:
            from mlx_lm import generate
            from mlx_lm.sample_utils import make_logits_processors, make_sampler

            with brain._lock:
                model, tokenizer = brain.ensure_loaded()
                swap_info = brain.activate_lobes(weights)
                prompt = _build_prompt_with_tools(tokenizer, msgs, req.tools, enable_thinking)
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
            return {
                "id": comp_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "message": msg_obj, "finish_reason": "tool_calls" if tool_calls else "stop"}],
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

        # Streaming SSE path (required by DeepSeek Harness UI — supports <think> + <tool_call>!)
        def event_stream() -> Iterator[str]:
            from mlx_lm import stream_generate
            from mlx_lm.sample_utils import make_logits_processors, make_sampler

            with brain._lock:
                model, tokenizer = brain.ensure_loaded()
                swap_info = brain.activate_lobes(weights)
                prompt = _build_prompt_with_tools(tokenizer, msgs, req.tools, enable_thinking)
                sampler = make_sampler(temp=temp, top_p=0.9)
                logits_processors = make_logits_processors(repetition_penalty=1.12, repetition_context_size=32)

                t0 = time.perf_counter()
                print(
                    f"[LM-GATEWAY STREAM] model={req.model} | swap={swap_info.get('swap_ms')}ms | "
                    f"weights={weights or 'BASE'} | rag_hits={vault_hits_used}",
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
                emitted_tools = False
                for resp in stream_generate(
                    model,
                    tokenizer,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    logits_processors=logits_processors,
                ):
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
                            for idx, tc in enumerate(calls):
                                emitted_tools = True
                                delta_tc = {
                                    "index": idx,
                                    "id": tc["id"],
                                    "type": "function",
                                    "function": tc["function"],
                                }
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

                if buf.strip():
                    if "<tool_call>" in buf:
                        before, calls = _extract_tool_calls(buf)
                        if before:
                            yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'content': before}, 'finish_reason': None}]})}\n\n"
                        for idx, tc in enumerate(calls):
                            emitted_tools = True
                            yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': idx, 'id': tc['id'], 'type': 'function', 'function': tc['function']}]}, 'finish_reason': None}]})}\n\n"
                    else:
                        key = "reasoning_content" if in_think else "content"
                        yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {key: buf.replace('<think>', '')}, 'finish_reason': None}]})}\n\n"

                elapsed = max(time.perf_counter() - t0, 1e-4)
                print(
                    f"[LM-GATEWAY DONE] {tok_count} toks in {elapsed:.1f}s ({tok_count/elapsed:.1f} tok/s) | tool_calls={emitted_tools}",
                    flush=True,
                )
                done_chunk = {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if emitted_tools else "stop"}],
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
