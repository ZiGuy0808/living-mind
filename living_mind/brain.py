from __future__ import annotations

import json
import re
import threading
import time
import types
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
import mlx_lm.models as _mlx_models
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from mlx_lm.tuner.dora import DoRAEmbedding, DoRALinear
from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear
from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters

# Native Qwen4-35B-A3B (`qwen4_moe`) registration + PR #2207 stop_gradient(ids) fix for LoRA grad checkpointing
_mlx_models.MODEL_REMAPPING.setdefault("qwen4_moe", "qwen4_exp")
try:
    from mlx_lm.models.qwen4_exp import layers as _q4_layers

    if not getattr(_q4_layers.DecoderLayer, "_lm_stop_grad_patched", False):
        _orig_q4_call = _q4_layers.DecoderLayer.__call__

        def _patched_q4_call(self, h, *, mask, conv_mask, cache, ids):
            return _orig_q4_call(
                self, h, mask=mask, conv_mask=conv_mask, cache=cache, ids=mx.stop_gradient(ids)
            )

        _q4_layers.DecoderLayer.__call__ = _patched_q4_call
        _q4_layers.DecoderLayer._lm_stop_grad_patched = True
except Exception:
    pass

from .config import DEFAULT_MODEL_ID, FUSED_DIR, LOBES_DIR, SCRATCH_DIR, ensure_dirs

from .cartridge_codec import (
    adapter_size_mb,
    adapter_weight_path,
    compute_pairwise_overlap_matrix,
    gram_vp_normalize,
    has_sealed_adapter,
    load_cartridge_tensors,
    merge_cartridges_knots_ties_fast,
    orthogonal_gain_normalize,
)
from .config import DEFAULT_MODEL_ID, LOBES_DIR
from .execution_trace import classify_lobe

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


_THINK_OPEN_TAG = chr(60) + "think" + chr(62)
_THINK_CLOSE_TAG = chr(60) + "/think" + chr(62)


def infer_lobe_domain_type(book_id: str, title: str = "", lobes_dir: Path = LOBES_DIR) -> str:
    """Delegate directly to the single canonical `classify_lobe` classifier."""
    return classify_lobe(book_id, title=title, lobes_dir=lobes_dir)


def enable_training_grad_checkpoint(model: nn.Module) -> None:
    """
    Safe training-only gradient checkpointing: wraps DecoderLayer.__call__ with mx.checkpoint
    STRICTLY when `self.training` is True, so post-training `generate_text()` runs at 100% full speed
    with ZERO checkpoint overhead!
    """
    layer_cls = type(model.layers[0])
    if getattr(layer_cls, "_living_mind_safe_ckpt", False):
        return
    orig_call = layer_cls.__call__

    def _safe_ckpt_call(self, *args, **kwargs):
        if not self.training:
            return orig_call(self, *args, **kwargs)
        from mlx_lm.tuner.trainer import grad_checkpoint

        def _inner(params, *a, **kw):
            self.update(params)
            return orig_call(self, *a, **kw)

        return mx.checkpoint(_inner)(self.trainable_parameters(), *args, **kwargs)

    layer_cls.__call__ = _safe_ckpt_call
    setattr(layer_cls, "_living_mind_safe_ckpt", True)


def strip_adapter_layers(model: nn.Module) -> nn.Module:
    """
    Completely remove ALL LoRA and DoRA adapter wrappers from the model,
    restoring the exact underlying quantized base layers with zero residue.
    """
    reset_layers = []
    for name, module in model.named_modules():
        if isinstance(module, (LoRALinear, DoRALinear, LoRASwitchLinear)):
            reset_layers.append((name, module.linear))
        elif isinstance(module, (LoRAEmbedding, DoRAEmbedding)):
            reset_layers.append((name, module.embedding))
    if reset_layers:
        model.update_modules(tree_unflatten(reset_layers))
    return model


def format_chat_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    enable_thinking: bool = False,
) -> str:
    """Safely format chat prompt with Qwen3.5 thinking toggle support."""
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    parts = [f"{m['role'].upper()}: {m['content']}" for m in messages]
    parts.append("ASSISTANT:")
    return "\n\n".join(parts)


def clean_model_output(text: str, keep_thinking: bool = False) -> str:
    if not keep_thinking:
        text = THINK_RE.sub("", text)
        # Also handle truncated unclosed <think> if max_tokens cut off
        if "<think>" in text and "</think>" not in text:
            text = text.split("<think>", 1)[0]
    return text.strip()


def _count_generated_tokens(tokenizer: Any, text: str) -> int:
    """Count decoded output tokens, with a conservative char/4 fallback."""
    if not text:
        return 0
    try:
        encoded = tokenizer.encode(text)
        return len(encoded) if encoded is not None else 0
    except Exception:
        return max(1, len(text) // 4)


def _hit_token_budget(tokenizer: Any, text: str, budget: Optional[int]) -> bool:
    """True when a generation call consumed its entire token budget."""
    if not budget or budget <= 0:
        return False
    return _count_generated_tokens(tokenizer, text) >= budget


def _load_adapter_weights_strict(
    model: nn.Module,
    weights: list[tuple[str, Any]] | dict[str, Any],
    *,
    source: str = "adapter",
) -> int:
    """
    Load adapter tensors while refusing to silently fall back to the frozen base model.
    Verifies that at least one adapter key actually matches a model parameter key; if 0 match,
    raises a clear RuntimeError describing the base-model / adapter layer-prefix mismatch.
    """
    items = list(weights.items()) if isinstance(weights, dict) else list(weights)
    if not items:
        return 0
    model_keys = {k for k, _ in tree_flatten(model.parameters())}
    matched = sum(1 for k, _ in items if k in model_keys)
    if matched == 0:
        adapter_sample = [k for k, _ in items[:3]]
        model_sample = sorted(model_keys)[:3]
        raise RuntimeError(
            f"{source}: 0/{len(items)} adapter tensor keys matched model parameter keys. "
            f"This usually means a base-model / adapter layer-prefix mismatch "
            f"(adapter keys e.g. {adapter_sample}, model keys e.g. {model_sample}). "
            f"Refusing to silently run the frozen base model."
        )
    model.load_weights(items, strict=False)
    return matched


def _looks_incomplete_output(text: str) -> bool:
    """Heuristic for a generation that was cut off mid-structure (tool call, JSON, code, clause)."""
    tail = text.rsplit("</think>", 1)[-1].strip()
    if not tail:
        return True
    if tail.count("<tool_call>") > tail.count("</tool_call>"):
        return True
    if tail.count("<function=") > tail.count("</function>"):
        return True
    if tail.count("{") > tail.count("}") or tail.count("[") > tail.count("]"):
        return True
    if tail.count("(") > tail.count(")"):
        return True
    if tail.count("```") % 2 == 1:
        return True
    if tail.endswith((",", ":", ";", "-", "=", "(", "{", "[", "<")):
        return True
    return False


class LivingBrain:
    """
    Apple Silicon MLX Core with:
    - Single loaded 4-bit base model (~3 GB unified memory)
    - Zero-residue hot-swapping of isolated Guarded Book Lobes
    - Exact Rank-Stack Live Synapse Mixing across multiple lobes (0 retraining!)
    - Before vs. After split comparison (raw base weights vs. learned lobe weights)
    - Optional permanent core weight fusion
    """

    def __init__(self, model_id: str = DEFAULT_MODEL_ID):
        ensure_dirs()
        self.model_id = model_id
        self.model: Optional[nn.Module] = None
        self.tokenizer: Optional[Any] = None
        self._lock = threading.RLock()
        self._active_signature: str = "base"
        self._active_lobes: dict[str, float] = {}
        self._load_time_s: Optional[float] = None

    def ensure_loaded(self) -> tuple[nn.Module, Any]:
        with self._lock:
            if self.model is None or self.tokenizer is None:
                t0 = time.perf_counter()
                self.model, self.tokenizer = load(self.model_id)
                self._load_time_s = round(time.perf_counter() - t0, 2)
                self._active_signature = "base"
                self._active_lobes = {}
            return self.model, self.tokenizer

    def status(self) -> dict[str, Any]:
        loaded = self.model is not None
        active_mem_mb = 0.0
        peak_mem_mb = 0.0
        if loaded:
            try:
                active_mem_mb = round(mx.get_active_memory() / (1024 * 1024), 1)
                peak_mem_mb = round(mx.get_peak_memory() / (1024 * 1024), 1)
            except Exception:
                pass
        return {
            "model_id": self.model_id,
            "loaded": loaded,
            "load_time_s": self._load_time_s,
            "active_signature": self._active_signature,
            "active_lobes": self._active_lobes,
            "active_mem_mb": active_mem_mb,
            "peak_mem_mb": peak_mem_mb,
        }

    def reset_to_base(self) -> None:
        with self._lock:
            model, _ = self.ensure_loaded()
            if self._active_signature != "base":
                strip_adapter_layers(model)
                mx.clear_cache()
                self._active_signature = "base"
                self._active_lobes = {}

    def activate_lobes(self, lobe_weights: dict[str, float], *, skip_normalize: bool = False) -> dict[str, Any]:
        """
        Wake ONLY the requested isolated Book Lobe(s) into memory.
        - {} -> Base model (0 lobes awake)
        - {book_id: 1.0} -> Direct load of that single isolated lobe
        - {lobe_a: 1.0, lobe_b: 1.0, ...} -> Orthogonality-Preserving Unscaled Rank-Stack Mixing!
          Concatenates lora_a along rank axis and scales each lora_b by eff_alpha_i:
          x @ A_mix @ B_mix == sum_i eff_alpha_i * (x @ A_i @ B_i) exactly!
        """
        t0 = time.perf_counter()
        with self._lock:
            model, _ = self.ensure_loaded()

            clean_weights = {
                bid: round(float(w), 4)
                for bid, w in lobe_weights.items()
                if float(w) > 0.01 and has_sealed_adapter(LOBES_DIR / bid)
            }

            if not clean_weights:
                self.reset_to_base()
                return {
                    "active_lobes": {},
                    "swap_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "cache_hit": True,
                }

            # V5.5 Orthogonality-Preserving Gain Normalization (~1.0 full gain on orthogonal adapters!)
            max_rho = 0.0
            if len(clean_weights) > 1 and not skip_normalize:
                clean_weights, max_rho = orthogonal_gain_normalize(clean_weights, LOBES_DIR)

            sig = json.dumps(clean_weights, sort_keys=True)
            if sig == self._active_signature:
                return {
                    "active_lobes": clean_weights,
                    "swap_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "cache_hit": True,
                    "max_rho": max_rho,
                }

            # Strip any previously active adapter cleanly
            strip_adapter_layers(model)

            # Fast path: single lobe at full strength (1.0) — supports BOTH INT8-packed and legacy FP16!
            if len(clean_weights) == 1:
                bid, alpha = next(iter(clean_weights.items()))
                adapter_dir = LOBES_DIR / bid / "adapters"
                if abs(alpha - 1.0) < 1e-3:
                    p_int8 = adapter_dir / "adapters.int8.safetensors"
                    if p_int8.exists():
                        cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
                        linear_to_lora_layers(
                            model,
                            int(cfg.get("num_layers", 16)),
                            dict(cfg.get("lora_parameters", {})),
                            use_dora=(cfg.get("fine_tune_type", "lora") == "dora"),
                        )
                        tensors = load_cartridge_tensors(adapter_dir, dtype=mx.bfloat16)
                        _load_adapter_weights_strict(
                            model, list(tensors.items()), source=f"single-lobe INT8 adapter '{bid}'"
                        )
                    else:
                        load_adapters(model, str(adapter_dir))
                    model.eval()
                    mx.eval(model.parameters())
                    self._active_signature = sig
                    self._active_lobes = clean_weights
                    return {
                        "active_lobes": clean_weights,
                        "swap_ms": round((time.perf_counter() - t0) * 1000, 2),
                        "cache_hit": False,
                    }

            # Multi-lobe path: load all requested cartridges (INT8 or FP16 transparently)
            loaded_configs = []
            loaded_tensors = []
            loaded_items = []
            for bid, alpha in clean_weights.items():
                adir = LOBES_DIR / bid / "adapters"
                cfg = json.loads((adir / "adapter_config.json").read_text())
                tensors = load_cartridge_tensors(adir, dtype=mx.bfloat16)
                loaded_configs.append((bid, alpha, cfg))
                loaded_tensors.append((bid, alpha, tensors))
                loaded_items.append((bid, alpha, tensors, cfg))

            base_cfg = loaded_configs[0][2]
            fine_tune_type = base_cfg.get("fine_tune_type", "lora")
            # Use max(num_layers) so heterogeneous stacks (e.g. 24L + 16L) never amputate deeper layers;
            # shallower adapters are cleanly zero-padded on layers they don't adapt!
            num_layers = max(int(cfg.get("num_layers", 16)) for _, _, cfg in loaded_configs)
            lora_params = dict(base_cfg.get("lora_parameters", {}))
            base_scale = float(lora_params.get("scale", 2.0)) or 2.0

            total_rank = sum(
                int(cfg.get("lora_parameters", {}).get("rank", 16))
                for _, _, cfg in loaded_configs
            )

            # For high-K (K >= 5 or total_rank > 64): TSV-M Orthogonal Procrustes Core Merger (~25 ms CPU!)
            # For K = 2..4 with total_rank <= 64 (e.g. Physics + Python + Math + Critic): Exact Unscaled Rank-Stack!
            if len(clean_weights) >= 5 or total_rank > 64:
                r_cap = 36
                mixed_weights, used_rank = merge_cartridges_knots_ties_fast(
                    loaded_items, density=0.55, r_cap=r_cap, base_scale=base_scale
                )
                lora_params["rank"] = used_rank
                linear_to_lora_layers(model, num_layers, lora_params, use_dora=False)
                _load_adapter_weights_strict(model, mixed_weights, source="multi-lobe TSV-M merged adapters")
                model.eval()
                mx.eval(model.parameters())
                self._active_signature = sig
                self._active_lobes = clean_weights
                return {
                    "active_lobes": clean_weights,
                    "swap_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "cache_hit": False,
                    "mixed_rank": used_rank,
                    "max_rho": max_rho,
                    "composition": "tsvm_procrustes_fast",
                }

            lora_params["rank"] = total_rank

            linear_to_lora_layers(
                model,
                num_layers,
                lora_params,
                use_dora=(fine_tune_type == "dora"),
            )

            # Merge tensors by exact rank concatenation (zero-padding shallower adapters on deeper layers!)
            all_keys: set[str] = set()
            for _, _, t in loaded_tensors:
                all_keys.update(t.keys())
            mixed_weights: list[tuple[str, mx.array]] = []
            for key in sorted(all_keys):
                ref_arr = next(t[key] for _, _, t in loaded_tensors if key in t)
                leaf = key.rsplit(".", 1)[-1]
                if leaf == "lora_a":
                    parts = []
                    for (_, _, t), (_, _, cfg) in zip(loaded_tensors, loaded_configs):
                        if key in t:
                            parts.append(t[key])
                        else:
                            r_i = int(cfg.get("lora_parameters", {}).get("rank", 16))
                            z_shape = (ref_arr.shape[0], r_i, ref_arr.shape[2]) if ref_arr.ndim == 3 else (ref_arr.shape[0], r_i)
                            parts.append(mx.zeros(z_shape, dtype=ref_arr.dtype))
                    arr = mx.concatenate(parts, axis=1)
                elif leaf == "lora_b":
                    concat_axis = 2 if ref_arr.ndim == 3 else 0
                    scaled_bs = []
                    for (_, alpha, t), (_, _, cfg) in zip(loaded_tensors, loaded_configs):
                        if key in t:
                            lobe_scale = float(cfg.get("lora_parameters", {}).get("scale", base_scale))
                            eff_alpha = alpha * (lobe_scale / base_scale)
                            scaled_bs.append(t[key] * mx.array(eff_alpha, dtype=t[key].dtype))
                        else:
                            r_i = int(cfg.get("lora_parameters", {}).get("rank", 16))
                            z_shape = (ref_arr.shape[0], ref_arr.shape[1], r_i) if ref_arr.ndim == 3 else (r_i, ref_arr.shape[1])
                            scaled_bs.append(mx.zeros(z_shape, dtype=ref_arr.dtype))
                    arr = mx.concatenate(scaled_bs, axis=concat_axis)
                elif leaf == "m":
                    present = [(alpha, t[key]) for _, alpha, t in loaded_tensors if key in t]
                    wsum = sum(alpha for alpha, _ in present) or 1.0
                    arr = sum(arr_i * mx.array(alpha / wsum, dtype=arr_i.dtype) for alpha, arr_i in present)
                else:
                    arr = ref_arr
                mixed_weights.append((key, arr))

            _load_adapter_weights_strict(model, mixed_weights, source="multi-lobe rank-stack merged adapters")
            model.eval()
            mx.eval(model.parameters())
            self._active_signature = sig
            self._active_lobes = clean_weights
            return {
                "active_lobes": clean_weights,
                "swap_ms": round((time.perf_counter() - t0) * 1000, 2),
                "cache_hit": False,
                "mixed_rank": total_rank,
            }

    def generate_text(
        self,
        messages: list[dict[str, str]],
        lobe_weights: Optional[dict[str, float]] = None,
        max_tokens: int = 320,
        temp: float = 0.25,
        enable_thinking: bool = False,
        strip_thinking: bool = True,
        max_think_tokens: Optional[int] = None,
        skip_normalize: bool = False,
    ) -> dict[str, Any]:
        hit_max_tokens = False
        think_chopped = False
        think_closed_near_cap = False
        unclosed_think = False
        truncation_reason: Optional[str] = None
        with self._lock:
            model, tokenizer = self.ensure_loaded()
            swap_info = self.activate_lobes(lobe_weights or {}, skip_normalize=skip_normalize)
            prompt = format_chat_prompt(tokenizer, messages, enable_thinking=enable_thinking)
            sampler = make_sampler(temp=temp, top_p=0.9)
            logits_processors = make_logits_processors(repetition_penalty=1.12, repetition_context_size=32)

            t0 = time.perf_counter()
            if enable_thinking and max_think_tokens is not None and max_think_tokens > 0:
                # Hard Thinking-Low Budget-Forcing (L1 / CoD 2025-2026):
                # Cap the think block at `max_think_tokens`; if still inside reasoning, close it
                # and resume straight into the final answer (<move> / <tool_call>) with 0 rambling loops!
                part1 = generate(
                    model,
                    tokenizer,
                    prompt=prompt,
                    max_tokens=max_think_tokens,
                    sampler=sampler,
                    logits_processors=logits_processors,
                    verbose=False,
                )
                if _THINK_CLOSE_TAG not in part1:
                    think_chopped = True
                    forced_prompt = prompt + part1 + "\n" + _THINK_CLOSE_TAG + "\n"
                    ans_budget = max(64, max_tokens - max_think_tokens)
                    part2 = generate(
                        model,
                        tokenizer,
                        prompt=forced_prompt,
                        max_tokens=ans_budget,
                        sampler=sampler,
                        logits_processors=logits_processors,
                        verbose=False,
                    )
                    hit_max_tokens = _hit_token_budget(tokenizer, part2, ans_budget)
                    raw_out = part1 + "\n" + _THINK_CLOSE_TAG + "\n" + part2
                else:
                    # Thought already closed inside part1. If part1 hit/nearly hit the think cap or
                    # was cut off mid-output, continue generating the remaining answer budget cleanly
                    # instead of returning a truncated answer and throwing away max_tokens - max_think_tokens!
                    used_toks = _count_generated_tokens(tokenizer, part1)
                    near_cap = used_toks >= max(1, int(max_think_tokens * 0.8))
                    think_closed_near_cap = near_cap
                    if near_cap:
                        # part1 consumed the think budget; resume with the remaining max_tokens - max_think_tokens
                        remaining_budget = max(64, max_tokens - max_think_tokens)
                    elif _looks_incomplete_output(part1):
                        remaining_budget = max(64, max_tokens - max(1, used_toks))
                    else:
                        remaining_budget = 0
                    if remaining_budget > 0:
                        part2 = generate(
                            model,
                            tokenizer,
                            prompt=prompt + part1,
                            max_tokens=remaining_budget,
                            sampler=sampler,
                            logits_processors=logits_processors,
                            verbose=False,
                        )
                        hit_max_tokens = _hit_token_budget(tokenizer, part2, remaining_budget)
                        raw_out = part1 + part2
                    else:
                        raw_out = part1
                        hit_max_tokens = _hit_token_budget(tokenizer, part1, max_tokens)
            else:
                raw_out = generate(
                    model,
                    tokenizer,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    logits_processors=logits_processors,
                    verbose=False,
                )
                hit_max_tokens = _hit_token_budget(tokenizer, raw_out, max_tokens)

            unclosed_think = raw_out.count(_THINK_OPEN_TAG) > raw_out.count(_THINK_CLOSE_TAG)
            if think_chopped:
                truncation_reason = "max_think_chop"
            elif hit_max_tokens:
                truncation_reason = "max_tokens"
            elif unclosed_think:
                truncation_reason = "unclosed_think"
            else:
                truncation_reason = None

            elapsed = max(time.perf_counter() - t0, 1e-4)
            text = clean_model_output(raw_out, keep_thinking=not strip_thinking)
            approx_toks = _count_generated_tokens(tokenizer, raw_out)
            if hit_max_tokens or think_chopped or unclosed_think or think_closed_near_cap:
                print(
                    f"[LM-TRUNC] reason={truncation_reason or 'near_cap'} "
                    f"hit_max_tokens={hit_max_tokens} think_chopped={think_chopped} "
                    f"think_closed_near_cap={think_closed_near_cap} unclosed_think={unclosed_think} "
                    f"max_tokens={max_tokens} max_think_tokens={max_think_tokens} out_tokens={approx_toks}",
                    flush=True,
                )
            return {
                "text": text,
                "elapsed_s": round(elapsed, 2),
                "tokens": approx_toks,
                "tok_per_s": round(approx_toks / elapsed, 1),
                "swap_info": swap_info,
                "xray": self.active_architecture_xray(),
                "hit_max_tokens": bool(hit_max_tokens),
                "think_chopped": bool(think_chopped),
                "think_closed_near_cap": bool(think_closed_near_cap),
                "unclosed_think": bool(unclosed_think),
                "truncation_reason": truncation_reason,
            }

    def _decompose_freeform_query(
        self,
        user_query: str,
        active_lobes: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """
        Living Mind V5.5 Free-Form Multi-LoRA DAG Micro-Planner:
        Splits ANY natural multi-domain prompt (2, 3, 4, 5+ LoRAs) into an ordered execution DAG:
          - Tier 1 (0 ms): Fast regex partition when explicit `(1) ... (2) ...` numbered clauses exist.
          - Tier 2 (~120 ms, Frozen Base JSON planner): Decomposes arbitrary free-form prompts,
            isolating each `factual_book` into its own FULL 1.0 phase while co-grouping coupled
            orthogonal `skill` adapters into ONE simultaneous ~1.0 phase with `depends_on` edges!
          - Deterministic Spectral Validator guarantees no phase ever mixes >=2 factual books or
            high-overlap adapters (rho >= 0.35).
        """
        lobes_use = active_lobes[:5]
        valid_ids = {a["book_id"] for a in lobes_use}
        meta_by_id = {}
        for a in lobes_use:
            bid = a["book_id"]
            title = a.get("title") or bid
            dtype = a.get("domain_type") or infer_lobe_domain_type(bid, title)
            meta_by_id[bid] = {"book_id": bid, "title": title, "domain_type": dtype}

        critics = [bid for bid, m in meta_by_id.items() if m["domain_type"] == "critic"]
        non_critics = [a for a in lobes_use if meta_by_id[a["book_id"]]["domain_type"] != "critic"]

        # Tier 1 Fast Path: Explicit numbered `(1) ... (2) ...` clauses (0 ms overhead!)
        raw_parts = [p.strip() for p in re.split(r"(?=\(\d+\)\s*)", user_query) if p.strip()]
        numbered_parts = [p for p in raw_parts if re.match(r"^\(\d+\)\s*", p)]
        if len(numbered_parts) >= 2 and len(non_critics) >= 2 and len(numbered_parts) == len(non_critics):
            assigned: dict[str, list[str]] = {a["book_id"]: [] for a in non_critics}
            unassigned: list[str] = []
            for part in numbered_parts:
                pl = part.lower()
                best_bid, best_hits = None, 0
                for a in non_critics:
                    bid = a["book_id"]
                    toks = set(re.findall(r"[a-z]{3,}", f"{bid} {meta_by_id[bid]['title']}".lower().replace("_", " ")))
                    toks -= {"the", "and", "for", "book", "books", "of", "academic", "star"}
                    hits = sum(1 for t in toks if t in pl)
                    if "kjv" in bid.lower() and any(k in pl for k in ("kjv", "kings", "judges", "samuel", "genesis", "exodus", "bible", "psalm", "gospel")):
                        hits += 3
                    if any(k in bid.lower() for k in ("python", "coding")) and any(k in pl for k in ("python", "function", "code", "script", "def ")):
                        hits += 3
                    if hits > best_hits:
                        best_bid, best_hits = bid, hits
                if best_bid and best_hits > 0:
                    assigned[best_bid].append(part)
                else:
                    unassigned.append(part)
            for u in unassigned:
                empty_bids = [a["book_id"] for a in non_critics if not assigned[a["book_id"]]]
                if empty_bids:
                    assigned[empty_bids[0]].append(u)
            if all(assigned[a["book_id"]] for a in non_critics):
                phases = []
                for idx, a in enumerate(non_critics, 1):
                    bid = a["book_id"]
                    cleaned = [re.sub(r"^\(\d+\)\s*", "", c).strip() for c in assigned[bid]]
                    phases.append({"id": f"p{idx}", "lobes": [bid], "query": " ".join(cleaned), "depends_on": []})
                return phases, critics

        # Tier 2: Free-Form Frozen Base DAG Micro-Planner (~120 ms)
        spec_lines = "\n".join(
            f"- {m['book_id']} ({m['domain_type']}): {m['title']}"
            for m in meta_by_id.values()
            if m["domain_type"] != "critic"
        )
        plan_prompt = (
            "Break the USER QUESTION into an ordered JSON execution plan across the available specialist modules.\n"
            "Rules:\n"
            "1. Each `factual_book` module MUST be in its OWN phase with a clean, self-contained question for ONLY its book.\n"
            "2. Coupled `skill` modules (e.g., physics + python, economics + math) that solve ONE combined task MAY be listed together in the same phase.\n"
            "3. If a later phase needs a number/fact from an earlier phase (e.g. a Python calculation using a book fact), list that phase id in `depends_on`.\n"
            "4. Use ONLY module ids from AVAILABLE MODULES.\n\n"
            f"AVAILABLE MODULES:\n{spec_lines}\n\n"
            f"USER QUESTION:\n{user_query}\n\n"
            'Return ONLY valid JSON: {"phases": [{"id": "p1", "lobes": ["..."], "query": "...", "depends_on": []}]}'
        )
        plan_out = self.generate_text(
            messages=[
                {"role": "system", "content": "Output valid compact JSON only. No markdown fences or commentary."},
                {"role": "user", "content": plan_prompt},
            ],
            lobe_weights={},
            max_tokens=260,
            temp=0.0,
            enable_thinking=False,
        )
        raw_txt = (plan_out.get("text") or "").strip()
        raw_txt = re.sub(r"^```(?:json)?\s*", "", raw_txt)
        raw_txt = re.sub(r"\s*```$", "", raw_txt)
        parsed_phases: list[dict[str, Any]] = []
        try:
            s, e = raw_txt.find("{"), raw_txt.rfind("}")
            if s != -1 and e > s:
                obj = json.loads(raw_txt[s : e + 1])
                if isinstance(obj.get("phases"), list):
                    parsed_phases = obj["phases"]
        except Exception:
            parsed_phases = []

        # Deterministic Validator + Spectral Overlap Safety Enforcer + Split-ID Remap & Topo Sort
        validated: list[dict[str, Any]] = []
        seen_non_critics: set[str] = set()
        split_id_map: dict[str, list[str]] = {}
        for ph in parsed_phases:
            if not isinstance(ph, dict):
                continue
            l_ids = [lid for lid in (ph.get("lobes") or []) if lid in valid_ids and meta_by_id[lid]["domain_type"] != "critic"]
            q_str = str(ph.get("query") or "").strip() or user_query
            deps = [str(d) for d in (ph.get("depends_on") or []) if isinstance(d, str)]
            if not l_ids:
                continue
            orig_pid = str(ph.get("id") or f"p{len(validated)+1}")
            # Enforce spectral + factual-book safety: split if >=2 factual books OR max_rho >= 0.35
            f_cnt = sum(1 for lid in l_ids if meta_by_id[lid]["domain_type"] == "factual_book")
            need_split = f_cnt >= 2 or (f_cnt >= 1 and len(l_ids) >= 2)
            if not need_split and len(l_ids) >= 2:
                G = compute_pairwise_overlap_matrix(l_ids, LOBES_DIR)
                off = G - np.eye(len(l_ids), dtype=np.float32)
                if float(np.max(off)) >= 0.35:
                    need_split = True
            if need_split:
                new_ids = []
                for sub_i, lid in enumerate(l_ids):
                    pid = f"{orig_pid}_{sub_i+1}"
                    new_ids.append(pid)
                    validated.append({"id": pid, "lobes": [lid], "query": q_str, "depends_on": list(deps)})
                    seen_non_critics.add(lid)
                split_id_map[orig_pid] = new_ids
            else:
                validated.append({"id": orig_pid, "lobes": l_ids, "query": q_str, "depends_on": list(deps)})
                seen_non_critics.update(l_ids)

        # Remap any downstream `depends_on` referencing a split phase ID!
        if split_id_map:
            for ph in validated:
                remapped: list[str] = []
                for d in ph.get("depends_on") or []:
                    if d in split_id_map:
                        remapped.extend(split_id_map[d])
                    else:
                        remapped.append(d)
                ph["depends_on"] = list(dict.fromkeys(remapped))

        # Topological sort so upstream dependencies ALWAYS execute before downstream phases
        if len(validated) >= 2:
            id_to_ph = {ph["id"]: ph for ph in validated}
            ordered: list[dict[str, Any]] = []
            done_ids: set[str] = set()
            remaining = list(validated)
            for _ in range(len(validated)):
                progressed = False
                for ph in list(remaining):
                    unresolved = [d for d in (ph.get("depends_on") or []) if d in id_to_ph and d not in done_ids and d != ph["id"]]
                    if not unresolved:
                        ordered.append(ph)
                        done_ids.add(ph["id"])
                        remaining.remove(ph)
                        progressed = True
                if not progressed:
                    ordered.extend(remaining)
                    break
            validated = ordered

        # Fallback: ensure every routed factual book participates; attach any unreferenced orthogonal skill
        # to an existing skill phase (rather than firing an off-topic full-query phase!)
        if not validated:
            for idx, a in enumerate(non_critics, 1):
                validated.append({"id": f"p{idx}", "lobes": [a["book_id"]], "query": user_query, "depends_on": []})
        else:
            for a in non_critics:
                bid = a["book_id"]
                if bid in seen_non_critics:
                    continue
                if meta_by_id[bid]["domain_type"] == "skill":
                    # Co-group into an existing compatible skill phase if one exists (with rho < 0.35)
                    attached = False
                    for ph in validated:
                        if all(meta_by_id[x]["domain_type"] == "skill" for x in ph["lobes"]) and len(ph["lobes"]) < 3:
                            cand = ph["lobes"] + [bid]
                            G = compute_pairwise_overlap_matrix(cand, LOBES_DIR)
                            off = G - np.eye(len(cand), dtype=np.float32)
                            if float(np.max(off)) < 0.35:
                                ph["lobes"].append(bid)
                                seen_non_critics.add(bid)
                                attached = True
                                break
                    if not attached:
                        validated.append({"id": f"p{len(validated)+1}", "lobes": [bid], "query": user_query, "depends_on": []})
                else:
                    validated.append({"id": f"p{len(validated)+1}", "lobes": [bid], "query": user_query, "depends_on": []})
        return validated, critics

    def generate_hybrid(
        self,
        user_query: str,
        active_lobes: list[dict[str, Any]],
        *,
        max_tokens: int = 380,
        brief_tokens: int = 160,
        temp: float = 0.05,
        enable_thinking: bool = False,
        max_think_tokens: Optional[int] = None,
        vault_context_by_lobe: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        """
        Living Mind V5.5 — Unified Simultaneous + Sequential Hybrid Multi-LoRA Engine (2–5+ LoRAs):
          - Stage 2 Spectral Auto-Dispatcher (<0.2 ms CPU):
              * Fast Path A (Simultaneous L2 Variance-Preserving Rank-Stack):
                If count(factual_book) == 0 AND total_rank <= 48 AND max_rho < 0.35 AND len <= 3,
                wakes ALL active orthogonal skills/critics simultaneously in ~10 ms, 1 forward pass!
              * Hybrid DAG Path B (Any Factual Book Alongside Other Modules OR High Overlap):
                Decomposes ANY free-form prompt into a topologically sorted execution DAG where each
                factual book runs isolated at 1.0 weight while coupled orthogonal skills stack
                simultaneously via L2-VP (passing upstream briefs along `depends_on` edges), then synthesizes!
        """
        t_total = time.perf_counter()
        lobes_use = [a for a in active_lobes[:5] if has_sealed_adapter(LOBES_DIR / a["book_id"])]
        if not lobes_use:
            return self.generate_text(
                [{"role": "user", "content": user_query}],
                lobe_weights={},
                max_tokens=max_tokens,
                temp=temp,
                enable_thinking=enable_thinking,
                max_think_tokens=max_think_tokens,
            )

        # Single-lobe fast path
        if len(lobes_use) == 1:
            bid = lobes_use[0]["book_id"]
            res = self.generate_text(
                [{"role": "user", "content": user_query}],
                lobe_weights={bid: 1.0},
                max_tokens=max_tokens,
                temp=temp,
                enable_thinking=enable_thinking,
                max_think_tokens=max_think_tokens,
            )
            res["dispatch_mode"] = "single_1.0"
            return res

        # Stage 2: Spectral-Overlap & Domain-Type Auto-Dispatcher (<0.2 ms CPU)
        bids = [a["book_id"] for a in lobes_use]
        dtypes = {
            a["book_id"]: (a.get("domain_type") or infer_lobe_domain_type(a["book_id"], a.get("title", "")))
            for a in lobes_use
        }
        factual_count = sum(1 for dt in dtypes.values() if dt == "factual_book")
        total_rank = 0
        for bid in bids:
            cfg_p = LOBES_DIR / bid / "adapters" / "adapter_config.json"
            r = 16
            if cfg_p.exists():
                try:
                    r = int(json.loads(cfg_p.read_text()).get("lora_parameters", {}).get("rank", 16))
                except Exception:
                    pass
            total_rank += r

        eff_weights, max_rho = orthogonal_gain_normalize({b: 1.0 for b in bids}, LOBES_DIR)

        # FAST PATH A: Simultaneous L2 Variance-Preserving Rank-Stack (ONLY pure orthogonal skills/critics, 0 factual books!)
        if factual_count == 0 and total_rank <= 48 and max_rho < 0.35 and len(bids) <= 3:
            out = self.generate_text(
                [{"role": "user", "content": user_query}],
                lobe_weights=eff_weights,
                max_tokens=max_tokens,
                temp=temp,
                enable_thinking=enable_thinking,
                max_think_tokens=max_think_tokens,
                skip_normalize=True,
            )
            out["dispatch_mode"] = "simultaneous_l2vp_stack"
            out["max_rho"] = max_rho
            out["phases"] = [
                {
                    "phase": f"Simultaneous L2-VP Stack ({len(bids)} LoRAs, rho={max_rho:.3f})",
                    "lobe_id": "+".join(bids),
                    "title": " + ".join(a.get("title") or a["book_id"] for a in lobes_use),
                    "weights": eff_weights,
                    "swap_ms": (out.get("swap_info") or {}).get("swap_ms", 0.0),
                    "elapsed_s": out.get("elapsed_s", 0.0),
                    "tokens": out.get("tokens", 0),
                    "brief_preview": (out.get("text") or "")[:220],
                }
            ]
            return out

        # PATH B: Hybrid Simultaneous + Sequential 1.0 Execution DAG
        dag_phases, critics = self._decompose_freeform_query(user_query, lobes_use)
        title_by_id = {a["book_id"]: (a.get("title") or a["book_id"]) for a in lobes_use}

        phases_log: list[dict[str, Any]] = []
        briefs_by_id: dict[str, str] = {}
        briefs_ordered: list[str] = []
        total_toks = 0
        total_swap_ms = 0.0

        for idx, ph in enumerate(dag_phases, 1):
            pid = ph["id"]
            p_lobes = ph["lobes"]
            p_query = ph["query"]
            deps = ph.get("depends_on") or []

            # Inject ONLY requested upstream dependency briefs!
            dep_ctx_parts = [f"VERIFIED UPSTREAM BRIEF ({d}):\n{briefs_by_id[d]}" for d in deps if d in briefs_by_id]
            vault_parts = [
                f"VERIFIED EXCERPTS ({title_by_id.get(b, b)}):\n{vault_context_by_lobe[b]}"
                for b in p_lobes
                if vault_context_by_lobe and vault_context_by_lobe.get(b)
            ]
            prefix = "\n\n".join(vault_parts + dep_ctx_parts)
            usr_p = f"{prefix}\n\n{p_query}" if prefix else p_query

            is_code_or_math = any(dtypes.get(b) == "skill" for b in p_lobes)
            p_weights = {b: 1.0 for b in p_lobes}
            if len(p_lobes) > 1:
                p_weights, p_rho = orthogonal_gain_normalize(p_weights, LOBES_DIR)
            else:
                p_rho = 0.0

            sys_msg = (
                "Answer EVERY part of the question completely, concisely, and factually from your memory before stopping. "
                "Include exact names, numbers, dates, and terms when known. "
                "If you do not know, say 'I do not know.'"
                if not is_code_or_math
                else (
                    "Solve the task accurately and concisely using any verified upstream facts provided. "
                    "When asked for code, write clean executable Python inside a ```python``` block."
                )
            )
            p_budget = max(brief_tokens, 320) if is_code_or_math else brief_tokens
            out = self.generate_text(
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_p}],
                lobe_weights=p_weights,
                max_tokens=p_budget,
                temp=temp,
                enable_thinking=False,
                skip_normalize=True,
            )
            sw_ms = float((out.get("swap_info") or {}).get("swap_ms", 0.0))
            total_swap_ms += sw_ms
            total_toks += int(out.get("tokens", 0))
            brief_txt = (out.get("text") or "").strip()
            briefs_by_id[pid] = brief_txt
            p_titles = " + ".join(title_by_id.get(b, b) for b in p_lobes)
            mode_tag = f"Simultaneous {len(p_lobes)}-LoRA" if len(p_lobes) > 1 else "100% Isolated"
            briefs_ordered.append(f"[{pid} · {p_titles} ({mode_tag})]:\n{brief_txt}")
            phases_log.append(
                {
                    "phase": f"Phase {idx} · {mode_tag} ({'+'.join(p_lobes)})",
                    "phase_id": pid,
                    "lobe_id": "+".join(p_lobes),
                    "title": p_titles,
                    "weights": p_weights,
                    "depends_on": deps,
                    "max_rho": p_rho,
                    "swap_ms": round(sw_ms, 2),
                    "elapsed_s": out.get("elapsed_s", 0.0),
                    "tokens": out.get("tokens", 0),
                    "brief_preview": brief_txt[:220],
                }
            )

        # Final Synthesis Pass (Base or Base + Rank-4 Critic @ 1.0!)
        synth_weights = {critics[0]: 1.0} if critics else {}
        synth_sys = (
            "You are Living Mind synthesizing verified specialist briefs gathered from isolated 100%-weight LoRA modules "
            "and simultaneous orthogonal skill stacks. Combine the exact facts, numbers, names, and code from EVERY relevant "
            "brief below into one clear, accurate, complete answer to the user's original question."
        )
        synth_user = (
            "SPECIALIST BRIEFS:\n\n"
            + "\n\n---\n\n".join(briefs_ordered)
            + f"\n\nORIGINAL USER QUESTION:\n{user_query}"
        )
        synth_out = self.generate_text(
            messages=[{"role": "system", "content": synth_sys}, {"role": "user", "content": synth_user}],
            lobe_weights=synth_weights,
            max_tokens=max_tokens,
            temp=temp,
            enable_thinking=False,
            skip_normalize=True,
        )
        synth_sw = float((synth_out.get("swap_info") or {}).get("swap_ms", 0.0))
        total_swap_ms += synth_sw
        total_toks += int(synth_out.get("tokens", 0))
        phases_log.append(
            {
                "phase": f"Final · Cross-Domain Synthesis ({critics[0] if critics else 'Frozen Base'})",
                "lobe_id": critics[0] if critics else "base_synthesizer",
                "title": title_by_id.get(critics[0], "Frozen Base Full-Attention Synthesizer") if critics else "Frozen Base Full-Attention Synthesizer",
                "weights": synth_weights or {"base": 1.0},
                "swap_ms": round(synth_sw, 2),
                "elapsed_s": synth_out.get("elapsed_s", 0.0),
                "tokens": synth_out.get("tokens", 0),
                "brief_preview": (synth_out.get("text") or "")[:220],
            }
        )

        elapsed = max(time.perf_counter() - t_total, 1e-4)
        return {
            "text": synth_out.get("text", ""),
            "elapsed_s": round(elapsed, 2),
            "tokens": total_toks,
            "tok_per_s": round(total_toks / elapsed, 1),
            "dispatch_mode": "hybrid_dag_sequential_plus_stack",
            "max_rho": max_rho,
            "swap_info": {
                "active_lobes": {b: 1.0 for b in bids},
                "swap_ms": round(total_swap_ms, 2),
                "cache_hit": False,
                "mode": "hybrid_dag",
            },
            "phases": phases_log,
            "xray": synth_out.get("xray") or self.active_architecture_xray(),
        }

    def generate_multiphase(
        self,
        user_query: str,
        active_lobes: list[dict[str, Any]],
        *,
        max_tokens: int = 320,
        brief_tokens: int = 130,
        temp: float = 0.1,
        vault_context_by_lobe: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        """
        Living Mind V5 — Zero-Dilution Multi-Phase 1.0 Sequential Hot-Swapping:
        Delegates cleanly to V5.5 `generate_hybrid` (preserving Tier-1 zero-latency numbered
        clause partitioning AND adding Tier-2 free-form DAG decomposition + simultaneous skill stacks!).
        """
        return self.generate_hybrid(
            user_query=user_query,
            active_lobes=active_lobes,
            max_tokens=max_tokens,
            brief_tokens=brief_tokens,
            temp=temp,
            vault_context_by_lobe=vault_context_by_lobe,
        )

    def inspect_lobe_weights(self, book_id: str) -> dict[str, Any]:
        """
        Compute exact per-layer weight-delta energy (||scale * B @ A|| proxy via ||A||_F * ||B||_F)
        from a sealed lobe's adapters.safetensors so you can literally see WHICH layers
        and projection types (MLP vs Self-Attention vs Frozen GatedDeltaNet) learned this book!
        """
        import math
        from safetensors import safe_open

        adir = LOBES_DIR / book_id / "adapters"
        sfile = adapter_weight_path(adir)
        cfile = adir / "adapter_config.json"
        if sfile is None or not sfile.exists():
            raise FileNotFoundError(f"No trained lobe found for {book_id}")

        cfg = json.loads(cfile.read_text()) if cfile.exists() else {}
        scale = float(cfg.get("lora_parameters", {}).get("scale", 2.0))
        rank = int(cfg.get("lora_parameters", {}).get("rank", 16))
        num_layers = int(cfg.get("num_layers", 16))

        pairs: dict[str, dict[str, float]] = {}
        total_params = 0
        tensors = load_cartridge_tensors(adir, dtype=mx.float32)
        for k, t_arr in tensors.items():
            arr = np.asarray(t_arr, dtype=np.float32)
            total_params += int(arr.size)
            prefix, leaf = k.rsplit(".", 1)
            if prefix not in pairs:
                pairs[prefix] = {}
            pairs[prefix][leaf] = float(math.sqrt(float((arr * arr).sum())))

        layer_energy: dict[int, dict[str, Any]] = {}
        module_energy: dict[str, float] = {}
        for prefix, norms in pairs.items():
            # e.g. "model.layers.24.mlp.down_proj"
            m = re.search(r"layers\.(\d+)\.(.+)", prefix)
            l_idx = int(m.group(1)) if m else -1
            mod_name = m.group(2) if m else prefix
            energy = scale * norms.get("lora_a", 0.0) * norms.get("lora_b", 0.0)
            module_energy[mod_name] = module_energy.get(mod_name, 0.0) + energy
            if l_idx not in layer_energy:
                layer_energy[l_idx] = {"layer": l_idx, "total_energy": 0.0, "mlp_energy": 0.0, "attn_energy": 0.0, "modules": []}
            layer_energy[l_idx]["total_energy"] += energy
            if "mlp" in mod_name:
                layer_energy[l_idx]["mlp_energy"] += energy
            else:
                layer_energy[l_idx]["attn_energy"] += energy
            layer_energy[l_idx]["modules"].append({"module": mod_name, "energy": round(energy, 4)})

        layers_sorted = sorted(layer_energy.values(), key=lambda x: x["layer"])
        for row in layers_sorted:
            row["total_energy"] = round(row["total_energy"], 4)
            row["mlp_energy"] = round(row["mlp_energy"], 4)
            row["attn_energy"] = round(row["attn_energy"], 4)

        return {
            "book_id": book_id,
            "fine_tune_type": cfg.get("fine_tune_type", "lora"),
            "rank": rank,
            "scale": scale,
            "adapted_layers_count": num_layers,
            "target_keys": cfg.get("lora_parameters", {}).get("keys", []),
            "adapter_params": total_params,
            "adapter_size_mb": round(sfile.stat().st_size / (1024 * 1024), 2),
            "module_energy": {k: round(v, 4) for k, v in sorted(module_energy.items(), key=lambda kv: kv[1], reverse=True)},
            "layers": layers_sorted,
        }

    def active_architecture_xray(self) -> dict[str, Any]:
        """Snapshot of exactly which transformer layers & lobes are currently active in MLX."""
        total_layers = len(self.model.layers) if self.model is not None else 0
        adapted_layers: list[dict[str, Any]] = []
        frozen_linear_attn_layers = 0
        full_attn_adapted = 0
        mlp_adapted = 0

        if self.model is not None:
            for idx, layer in enumerate(self.model.layers):
                mods = []
                for name, m in layer.named_modules():
                    if isinstance(m, (LoRALinear, DoRALinear, LoRASwitchLinear)):
                        mods.append(name)
                        if "mlp" in name:
                            mlp_adapted += 1
                        elif "self_attn" in name:
                            full_attn_adapted += 1
                is_linear = bool(getattr(layer, "is_linear", False) or getattr(layer, "layer_type", "") == "linear_attention")
                if is_linear:
                    frozen_linear_attn_layers += 1
                if mods:
                    adapted_layers.append(
                        {
                            "layer": idx,
                            "block_type": "GatedDeltaNet+MLP" if is_linear else "FullAttn+MLP",
                            "active_adapters": mods,
                        }
                    )

        mem_mb = 0.0
        try:
            mem_mb = round(mx.get_active_memory() / (1024 * 1024), 1)
        except Exception:
            pass

        return {
            "base_model": self.model_id,
            "total_layers": total_layers,
            "active_lobes": dict(self._active_lobes),
            "adapted_layer_count": len(adapted_layers),
            "mlp_adapters_firing": mlp_adapted,
            "full_attn_adapters_firing": full_attn_adapted,
            "gated_deltanet_ssm_layers_frozen": frozen_linear_attn_layers,
            "active_gpu_mem_mb": mem_mb,
            "adapted_layers_sample": adapted_layers[:8] + (adapted_layers[-4:] if len(adapted_layers) > 8 else []),
        }

    def fuse_lobe_permanently(self, book_id: str) -> dict[str, Any]:
        """
        Permanently fuse a book's DoRA/LoRA lobe into a standalone quantized model copy
        using mlx_lm.fuse (W_new = W_base + alpha * B @ A).
        """
        import subprocess
        import sys

        adapter_dir = LOBES_DIR / book_id / "adapters"
        if not (adapter_dir / "adapters.safetensors").exists():
            raise FileNotFoundError(f"No trained lobe found for {book_id}")
        out_dir = FUSED_DIR / f"{book_id}_fused"
        out_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        cmd = [
            sys.executable,
            "-m",
            "mlx_lm",
            "fuse",
            "--model",
            self.model_id,
            "--adapter-path",
            str(adapter_dir),
            "--save-path",
            str(out_dir),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Fuse failed: {res.stderr[-800:]}")
        return {
            "book_id": book_id,
            "fused_path": str(out_dir),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
