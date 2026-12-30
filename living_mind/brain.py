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
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from mlx_lm.tuner.dora import DoRAEmbedding, DoRALinear
from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear
from mlx_lm.tuner.utils import linear_to_lora_layers, load_adapters

from .config import DEFAULT_MODEL_ID, FUSED_DIR, LOBES_DIR, SCRATCH_DIR, ensure_dirs

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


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
                if float(w) > 0.01
                and (LOBES_DIR / bid / "adapters" / "adapters.safetensors").exists()
            }

            if not clean_weights:
                self.reset_to_base()
                return {
                    "active_lobes": {},
                    "swap_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "cache_hit": True,
                }

            # Normalize weights so multi-lobe blend stays well-scaled
            total_w = sum(clean_weights.values())
            if len(clean_weights) > 1 and total_w > 0:
                clean_weights = {k: round(v / total_w, 4) for k, v in clean_weights.items()}

            sig = json.dumps(clean_weights, sort_keys=True)
            if sig == self._active_signature:
                return {
                    "active_lobes": clean_weights,
                    "swap_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "cache_hit": True,
                }

            # Strip any previously active adapter cleanly
            strip_adapter_layers(model)

            # Fast path: single lobe at full strength (1.0)
            if len(clean_weights) == 1:
                bid, alpha = next(iter(clean_weights.items()))
                adapter_dir = LOBES_DIR / bid / "adapters"
                if abs(alpha - 1.0) < 1e-3:
                    load_adapters(model, str(adapter_dir))
                    mx.eval(model.parameters())
                    self._active_signature = sig
                    self._active_lobes = clean_weights
                    return {
                        "active_lobes": clean_weights,
                        "swap_ms": round((time.perf_counter() - t0) * 1000, 2),
                        "cache_hit": False,
                    }

            # General path: Exact Rank-Stack Synapse Mixer for 1 (scaled) or N lobes!
            loaded_configs = []
            loaded_tensors = []
            for bid, alpha in clean_weights.items():
                adir = LOBES_DIR / bid / "adapters"
                cfg = json.loads((adir / "adapter_config.json").read_text())
                tensors = mx.load(str(adir / "adapters.safetensors"))
                loaded_configs.append((bid, alpha, cfg))
                loaded_tensors.append((bid, alpha, tensors))

            # Use common structure from first lobe; stack ranks across all lobes
            base_cfg = loaded_configs[0][2]
            fine_tune_type = base_cfg.get("fine_tune_type", "lora")
            num_layers = int(base_cfg.get("num_layers", 16))
            lora_params = dict(base_cfg.get("lora_parameters", {}))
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

            # Merge tensors by exact rank concatenation
            all_keys = set(loaded_tensors[0][2].keys())
            mixed_weights: list[tuple[str, mx.array]] = []
            for key in sorted(all_keys):
                if not all(key in t for _, _, t in loaded_tensors):
                    continue
                leaf = key.rsplit(".", 1)[-1]
                if leaf == "lora_a":
                    # shape: (in_dims, rank) -> concat along axis=1
                    arr = mx.concatenate([t[key] for _, _, t in loaded_tensors], axis=1)
                elif leaf == "lora_b":
                    # shape: (rank, out_dims) -> scale each by alpha_i and concat along axis=0
                    arr = mx.concatenate(
                        [t[key] * mx.array(alpha, dtype=t[key].dtype) for _, alpha, t in loaded_tensors],
                        axis=0,
                    )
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
    ) -> dict[str, Any]:
        with self._lock:
            model, tokenizer = self.ensure_loaded()
            swap_info = self.activate_lobes(lobe_weights or {})
            prompt = format_chat_prompt(tokenizer, messages, enable_thinking=enable_thinking)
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
            text = clean_model_output(raw_out, keep_thinking=enable_thinking)
            approx_toks = len(tokenizer.encode(raw_out)) if raw_out else 0
            return {
                "text": text,
                "elapsed_s": round(elapsed, 2),
                "tokens": approx_toks,
                "tok_per_s": round(approx_toks / elapsed, 1),
                "swap_info": swap_info,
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
