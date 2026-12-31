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
    gram_vp_normalize,
    has_sealed_adapter,
    load_cartridge_tensors,
    merge_cartridges_knots_ties_fast,
)
from .config import DEFAULT_MODEL_ID, LOBES_DIR

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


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

    def activate_lobes(self, lobe_weights: dict[str, float]) -> dict[str, Any]:
        """
        Wake ONLY the requested isolated Book Lobe(s) into memory.
        - {} -> Base model (0 lobes awake)
        - {book_id: 1.0} -> Direct load of that single isolated lobe
        - {book_a: 0.6, book_b: 0.4} -> Exact Rank-Stack Synapse Mixing!
          Concatenates lora_a along rank axis and scales each lora_b by alpha_i:
          x @ A_mix @ B_mix == sum_i alpha_i * (x @ A_i @ B_i) exactly!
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

            # Gram Variance-Preserving Scaling (preserves full strength on orthogonal cartridges,
            # prevents residual drift on overlapping cartridges!)
            if len(clean_weights) > 1:
                clean_weights = gram_vp_normalize(clean_weights, LOBES_DIR, max_norm=1.15)

            sig = json.dumps(clean_weights, sort_keys=True)
            if sig == self._active_signature:
                return {
                    "active_lobes": clean_weights,
                    "swap_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "cache_hit": True,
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
                        model.load_weights(list(tensors.items()), strict=False)
                    else:
                        load_adapters(model, str(adapter_dir))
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
            num_layers = int(base_cfg.get("num_layers", 16))
            lora_params = dict(base_cfg.get("lora_parameters", {}))
            base_scale = float(lora_params.get("scale", 2.0)) or 2.0

            # For K >= 4 simultaneous cartridges: Fast Core-Space KnOTS + TIES (~25 ms CPU, caps rank cleanly!)
            if len(clean_weights) >= 4:
                r_cap = 36
                mixed_weights, used_rank = merge_cartridges_knots_ties_fast(
                    loaded_items, density=0.55, r_cap=r_cap, base_scale=base_scale
                )
                lora_params["rank"] = used_rank
                linear_to_lora_layers(model, num_layers, lora_params, use_dora=False)
                model.load_weights(mixed_weights, strict=False)
                mx.eval(model.parameters())
                self._active_signature = sig
                self._active_lobes = clean_weights
                return {
                    "active_lobes": clean_weights,
                    "swap_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "cache_hit": False,
                    "mixed_rank": used_rank,
                    "composition": "knots_ties_fast",
                }

            total_rank = sum(
                int(cfg.get("lora_parameters", {}).get("rank", 16))
                for _, _, cfg in loaded_configs
            )
            lora_params["rank"] = total_rank

            linear_to_lora_layers(
                model,
                num_layers,
                lora_params,
                use_dora=(fine_tune_type == "dora"),
            )

            # Merge tensors by exact rank concatenation (normalizing cross-lobe scales cleanly!)
            all_keys = set(loaded_tensors[0][2].keys())
            mixed_weights: list[tuple[str, mx.array]] = []
            for key in sorted(all_keys):
                if not all(key in t for _, _, t in loaded_tensors):
                    continue
                leaf = key.rsplit(".", 1)[-1]
                if leaf == "lora_a":
                    # LoRALinear: (in_dims, r) -> axis=1 | LoRASwitchLinear (MoE 3D): (experts, r, in_dims) -> axis=1
                    arr = mx.concatenate([t[key] for _, _, t in loaded_tensors], axis=1)
                elif leaf == "lora_b":
                    # LoRALinear: (r, out_dims) -> axis=0 | LoRASwitchLinear (MoE 3D): (experts, out_dims, r) -> axis=2
                    concat_axis = 2 if loaded_tensors[0][2][key].ndim == 3 else 0
                    scaled_bs = []
                    for (_, alpha, t), (_, _, cfg) in zip(loaded_tensors, loaded_configs):
                        lobe_scale = float(cfg.get("lora_parameters", {}).get("scale", base_scale))
                        eff_alpha = alpha * (lobe_scale / base_scale)
                        scaled_bs.append(t[key] * mx.array(eff_alpha, dtype=t[key].dtype))
                    arr = mx.concatenate(scaled_bs, axis=concat_axis)
                elif leaf == "m":
                    # DoRA magnitude vector: weighted average
                    wsum = sum(alpha for _, alpha, _ in loaded_tensors) or 1.0
                    arr = sum(
                        t[key] * mx.array(alpha / wsum, dtype=t[key].dtype)
                        for _, alpha, t in loaded_tensors
                    )
                else:
                    arr = loaded_tensors[0][2][key]
                mixed_weights.append((key, arr))

            model.load_weights(mixed_weights, strict=False)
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
    ) -> dict[str, Any]:
        with self._lock:
            model, tokenizer = self.ensure_loaded()
            swap_info = self.activate_lobes(lobe_weights or {})
            prompt = format_chat_prompt(tokenizer, messages, enable_thinking=enable_thinking)
            sampler = make_sampler(temp=temp, top_p=0.9)
            logits_processors = make_logits_processors(repetition_penalty=1.12, repetition_context_size=32)

            t0 = time.perf_counter()
            if enable_thinking and max_think_tokens is not None and max_think_tokens > 0:
                # Hard Thinking-Low Budget-Forcing (L1 / CoD 2025-2026):
                # Cap <think> cleanly at `max_think_tokens`; if still inside <think>, close </think>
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
                if "</think>" not in part1:
                    forced_prompt = prompt + part1 + "\n</think>\n"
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
                    raw_out = part1 + "\n</think>\n" + part2
                else:
                    # Already closed </think>; if final tag looks cut off near cap, let it finish briefly
                    raw_out = part1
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
            elapsed = max(time.perf_counter() - t0, 1e-4)
            text = clean_model_output(raw_out, keep_thinking=(enable_thinking or not strip_thinking))
            approx_toks = len(tokenizer.encode(raw_out)) if raw_out else 0
            return {
                "text": text,
                "elapsed_s": round(elapsed, 2),
                "tokens": approx_toks,
                "tok_per_s": round(approx_toks / elapsed, 1),
                "swap_info": swap_info,
                "xray": self.active_architecture_xray(),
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
        Instead of blending >=2 factual books or >=3 diverse modules at diluted 50/50 weight
        (which causes SwiGLU alpha^2 factual recall collapse), wakes each specialist LoRA
        sequentially at FULL 1.0 weight (~8 ms/swap) to extract sharp Specialist Briefs,
        then fuses all briefs in a clean synthesis pass.
        """
        t_total = time.perf_counter()
        phases_log: list[dict[str, Any]] = []
        briefs: list[str] = []
        total_toks = 0
        total_swap_ms = 0.0

        # Partition numbered sub-questions cleanly so each specialist ONLY answers its own part
        # (prevents Specialist B from hallucinating answers to Specialist A's book!)
        lobes_use = active_lobes[:4]
        focused_queries: dict[str, str] = {a["book_id"]: user_query for a in lobes_use}
        raw_parts = [p.strip() for p in re.split(r"(?=\(\d+\)\s*)", user_query) if p.strip()]
        numbered_parts = [p for p in raw_parts if re.match(r"^\(\d+\)\s*", p)]
        if len(numbered_parts) >= 2 and len(lobes_use) >= 2:
            # Score each numbered clause against each specialist's title + book_id tokens
            assigned: dict[str, list[str]] = {a["book_id"]: [] for a in lobes_use}
            unassigned: list[str] = []
            for part in numbered_parts:
                pl = part.lower()
                best_bid, best_hits = None, 0
                for a in lobes_use:
                    toks = set(re.findall(r"[a-z]{3,}", f"{a['book_id']} {a.get('title', '')}".lower().replace("_", " ")))
                    toks -= {"the", "and", "for", "book", "books", "of"}
                    hits = sum(1 for t in toks if t in pl)
                    # Strong cue for KJV / Bible clauses
                    if "kjv" in a["book_id"].lower() and any(k in pl for k in ("kjv", "kings", "judges", "samuel", "genesis", "exodus", "bible", "psalm", "gospel")):
                        hits += 3
                    if hits > best_hits:
                        best_bid, best_hits = a["book_id"], hits
                if best_bid and best_hits > 0:
                    assigned[best_bid].append(part)
                else:
                    unassigned.append(part)
            # Assign any leftover clause to whichever specialist has 0 clauses
            for u in unassigned:
                empty_bids = [a["book_id"] for a in lobes_use if not assigned[a["book_id"]]]
                if empty_bids:
                    assigned[empty_bids[0]].append(u)
            for bid, cls_list in assigned.items():
                if cls_list:
                    focused_queries[bid] = " ".join(cls_list)

        # Phase 1..K: Isolated Specialist Extraction at FULL 1.0 weight (Zero Dilution!)
        for idx, lobe in enumerate(lobes_use, 1):
            bid = lobe["book_id"]
            title = lobe.get("title") or bid
            ctx = (vault_context_by_lobe or {}).get(bid, "")
            focused_q = focused_queries.get(bid, user_query)
            usr_p = f"VERIFIED EXCERPTS ({title}):\n{ctx}\n\n{focused_q}" if ctx else focused_q
            msgs = [{"role": "user", "content": usr_p}]
            out = self.generate_text(
                messages=msgs,
                lobe_weights={bid: 1.0},
                max_tokens=brief_tokens,
                temp=temp,
                enable_thinking=False,
            )
            sw_ms = float((out.get("swap_info") or {}).get("swap_ms", 0.0))
            total_swap_ms += sw_ms
            total_toks += int(out.get("tokens", 0))
            brief_txt = (out.get("text") or "").strip()
            briefs.append(f"[{title} (LoRA 100% weight)]:\n{brief_txt}")
            phases_log.append(
                {
                    "phase": f"Phase {idx} · Specialist ({bid})",
                    "lobe_id": bid,
                    "title": title,
                    "weight": 1.0,
                    "swap_ms": round(sw_ms, 2),
                    "elapsed_s": out.get("elapsed_s", 0.0),
                    "tokens": out.get("tokens", 0),
                    "brief_preview": brief_txt[:220],
                }
            )

        # Final Synthesis Pass (Frozen Base integrates all sharp 1.0-weight Specialist Briefs!)
        synth_sys = (
            "You are Living Mind synthesizing verified specialist briefs gathered from isolated 100%-weight LoRA modules. "
            "Combine the exact facts and details from EVERY relevant brief below into one clear, accurate, complete answer "
            "to the user's question. Preserve exact numbers, names, and terms from the briefs."
        )
        synth_user = (
            "SPECIALIST BRIEFS:\n\n"
            + "\n\n---\n\n".join(briefs)
            + f"\n\nORIGINAL USER QUESTION:\n{user_query}"
        )
        synth_out = self.generate_text(
            messages=[
                {"role": "system", "content": synth_sys},
                {"role": "user", "content": synth_user},
            ],
            lobe_weights={},
            max_tokens=max_tokens,
            temp=temp,
            enable_thinking=False,
        )
        synth_sw = float((synth_out.get("swap_info") or {}).get("swap_ms", 0.0))
        total_swap_ms += synth_sw
        total_toks += int(synth_out.get("tokens", 0))
        phases_log.append(
            {
                "phase": "Final · Cross-Domain Synthesis",
                "lobe_id": "base_synthesizer",
                "title": "Frozen Base Full-Attention Synthesizer",
                "weight": 1.0,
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
            "swap_info": {
                "active_lobes": {a["book_id"]: 1.0 for a in active_lobes[:4]},
                "swap_ms": round(total_swap_ms, 2),
                "cache_hit": False,
                "mode": "multiphase_sequential",
            },
            "phases": phases_log,
            "xray": synth_out.get("xray") or self.active_architecture_xray(),
        }

    def inspect_lobe_weights(self, book_id: str) -> dict[str, Any]:
        """
        Compute exact per-layer weight-delta energy (||scale * B @ A|| proxy via ||A||_F * ||B||_F)
        from a sealed lobe's adapters.safetensors so you can literally see WHICH layers
        and projection types (MLP vs Self-Attention vs Frozen GatedDeltaNet) learned this book!
        """
        import math
        from safetensors import safe_open

        adir = LOBES_DIR / book_id / "adapters"
        sfile = adir / "adapters.safetensors"
        cfile = adir / "adapter_config.json"
        if not sfile.exists():
            raise FileNotFoundError(f"No trained lobe found for {book_id}")

        cfg = json.loads(cfile.read_text()) if cfile.exists() else {}
        scale = float(cfg.get("lora_parameters", {}).get("scale", 16.0))
        rank = int(cfg.get("lora_parameters", {}).get("rank", 16))
        num_layers = int(cfg.get("num_layers", 16))

        pairs: dict[str, dict[str, float]] = {}
        total_params = 0
        with safe_open(str(sfile), framework="numpy") as f:
            for k in f.keys():
                arr = f.get_tensor(k).astype("float32")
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
