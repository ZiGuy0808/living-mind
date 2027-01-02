#!/usr/bin/env python3
"""
Track W402: Two-Pass Offline-Cached On-Policy Context Distillation (OPCD) + SFT anchor
trainer for the DeepSeek Harness core lobe (`dsh_harness_core`).

Strict rules:
- 0.0 GB GPU for --dry-run/--smoke-test (NO MLX model load).
- NEVER load two models simultaneously.
- Every GPU stage acquires OneModelGPULease and flushes Metal cache on release.
- Uses Qwen 4 <tool_call> XML format in training data.
- Packs final adapter as INT8 via living_mind.cartridge_codec.save_cartridge_int8.
- Writes lobe_meta.json domain guard so dsh_harness_core never leaks into unrelated prompts.

Stages:
  --stage rollouts : load frozen base once, generate k student rollouts under stripped prompt
  --stage teacher  : load frozen base once, score rollouts against bloated teacher prefix cache,
                     save sparse top-K (K=64) teacher logprobs+indices to .npz
  --stage train    : train rank-16 LoRA on cached sparse distill targets (+ optional SFT anchor)
  --stage all      : rollouts -> teacher -> train (sequential, one model load at a time)

Modes:
  --mode opcd      : L = (1-lambda_sft)*KL_reverse(student||teacher_topK) + lambda_sft*L_sft
  --mode sft       : SFT-only fast baseline on the same deck/completions

Usage:
  python tools/train_harness_opcd_v2.py --dry-run
  python tools/train_harness_opcd_v2.py --stage rollouts --model /path/to/Qwen4-35B-MLX
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_MODEL = os.environ.get("LM_BASE_MODEL", "mlx-community/Qwen3.5-35B-A3B-4bit")
DEFAULT_DECK = REPO_ROOT / "data" / "harness_distill" / "harness_distill_deck_v2.jsonl"
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "harness_distill" / "opcd_cache_v2"
DEFAULT_ADAPTER_DIR = REPO_ROOT / "data" / "lobes" / "dsh_harness_core" / "adapters"
DEFAULT_META_PATH = REPO_ROOT / "data" / "lobes" / "dsh_harness_core" / "lobe_meta.json"
BENCH_PATH = REPO_ROOT / "benchmarks" / "bench_harness_prompt_distill.py"
BUILDER_V2_PATH = REPO_ROOT / "tools" / "build_harness_distill_deck_v2.py"

LORA_RANK = 16
LORA_LAYERS = 16
LORA_DROPOUT = 0.0
LORA_SCALE = 2.0
LEARNING_RATE = 1e-4
WARMUP_STEPS = 8
MAX_SEQ_LENGTH = 1536
TOP_K = 64
DEFAULT_K_ROLLOUTS = 2
DEFAULT_LAMBDA_SFT = 0.25
SEED = 402


# ─── Utilities ───────────────────────────────────────────────────────────────

def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module at {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_bench_prompts() -> list[str]:
    bench = _load_module(BENCH_PATH, "_bench_prompts")
    return [t["prompt"] for t in bench.TASKS]


def load_bench_builder():
    return _load_module(BENCH_PATH, "_bench_mod")


def load_deck_rows(deck_path: Path) -> list[dict[str, Any]]:
    rows = []
    with deck_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"Empty deck: {deck_path}")
    return rows


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass


def _lora_config() -> dict[str, Any]:
    return {
        "model": None,
        "format": "mlx_lora",
        "num_layers": LORA_LAYERS,
        "lora_parameters": {
            "rank": LORA_RANK,
            "scale": LORA_SCALE,
            "dropout": LORA_DROPOUT,
            "keys": [
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "self_attn.gate_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
                "mlp.switch_mlp.gate_proj", "mlp.switch_mlp.up_proj", "mlp.switch_mlp.down_proj",
                "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
            ],
        },
    }

# ─── Pure math (NumPy) — no MLX model load required ─────────────────────────

def _logsumexp_np(x, axis=-1, keepdims=False):
    import numpy as np
    m = np.max(x, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    if not keepdims:
        out = np.squeeze(out, axis=axis)
        m2 = np.squeeze(m, axis=axis)
        return m2 + np.log(np.sum(np.exp(x - np.expand_dims(m2, axis=axis)), axis=axis))
    return out


def log_softmax_np(x, axis=-1):
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    m = np.max(x, axis=axis, keepdims=True)
    return x - m - np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))


def softmax_np(x, axis=-1):
    import numpy as np
    z = log_softmax_np(x, axis=axis)
    return np.exp(z)


def sparse_topk_reverse_kl_np(
    student_logits: Any,
    teacher_topk_indices: Any,
    teacher_topk_logprobs: Any,
    token_mask: Optional[Any] = None,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """
    Reverse KL over teacher top-K support (renormalized).

    student_logits: (T, V)
    teacher_topk_indices: (T, K) int
    teacher_topk_logprobs: (T, K) float (logprobs from teacher, may be unnormalized over K)
    token_mask: (T,) bool/0-1, True for tokens to include

    Returns dict with loss (scalar), per_token, and diagnostics.
    """
    import numpy as np
    logits = np.asarray(student_logits, dtype=np.float32)
    idx = np.asarray(teacher_topk_indices, dtype=np.int64)
    t_lp = np.asarray(teacher_topk_logprobs, dtype=np.float32)
    if logits.ndim != 2:
        raise ValueError(f"student_logits must be (T,V), got {logits.shape}")
    T, V = logits.shape
    if idx.shape != t_lp.shape or idx.shape[0] != T:
        raise ValueError(f"shape mismatch: logits {logits.shape} idx {idx.shape} t_lp {t_lp.shape}")
    K = idx.shape[1]
    if K < 1:
        raise ValueError("K must be >=1")

    # Normalize teacher over topK support
    t_lp_norm = t_lp - _logsumexp_np(t_lp, axis=-1, keepdims=True)
    p_t = np.exp(t_lp_norm)

    # Student logprobs over full vocab, then gather topK indices
    s_lp_full = log_softmax_np(logits, axis=-1)
    row = np.arange(T)[:, None]
    s_lp_k = s_lp_full[row, np.clip(idx, 0, V - 1)]
    # Renormalize student over same support for stable reverse-KL on truncated support
    s_lp_k_norm = s_lp_k - _logsumexp_np(s_lp_k, axis=-1, keepdims=True)
    p_s = np.exp(s_lp_k_norm)

    # reverse KL: KL(p_s || p_t) = sum p_s * (log p_s - log p_t)
    per_token = np.sum(p_s * (s_lp_k_norm - t_lp_norm), axis=-1)
    per_token = np.where(np.isfinite(per_token), per_token, 0.0).astype(np.float32)
    per_token = np.maximum(per_token, 0.0)

    if token_mask is None:
        mask = np.ones((T,), dtype=np.float32)
    else:
        mask = np.asarray(token_mask, dtype=np.float32).reshape(-1)
        if mask.shape[0] != T:
            raise ValueError("token_mask length mismatch")
    denom = float(np.sum(mask))
    if denom <= 0:
        loss = float(np.mean(per_token))
    else:
        loss = float(np.sum(per_token * mask) / denom)

    return {
        "loss": loss,
        "per_token": per_token,
        "p_teacher_topk": p_t,
        "p_student_topk": p_s,
        "support_size": K,
        "token_count": int(denom) if denom > 0 else T,
    }


def sft_cross_entropy_np(
    student_logits: Any,
    target_ids: Any,
    token_mask: Optional[Any] = None,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Standard SFT cross-entropy over target tokens."""
    import numpy as np
    logits = np.asarray(student_logits, dtype=np.float32)
    targets = np.asarray(target_ids, dtype=np.int64).reshape(-1)
    if logits.ndim != 2:
        raise ValueError(f"student_logits must be (T,V), got {logits.shape}")
    T, V = logits.shape
    if targets.shape[0] != T:
        raise ValueError("target length mismatch")
    lp = log_softmax_np(logits, axis=-1)
    row = np.arange(T)
    safe_targets = np.where((targets >= 0) & (targets < V), targets, 0)
    nll = -lp[row, safe_targets]
    valid = (targets != ignore_index) & (targets >= 0) & (targets < V)
    if token_mask is not None:
        mask = np.asarray(token_mask).reshape(-1).astype(bool)
        valid = valid & mask
    if not np.any(valid):
        loss = 0.0
    else:
        loss = float(np.mean(nll[valid]))
    return {"loss": loss, "per_token_nll": nll.astype(np.float32), "token_count": int(np.sum(valid))}


def combined_opcd_loss_np(
    student_logits: Any,
    teacher_topk_indices: Any,
    teacher_topk_logprobs: Any,
    target_ids: Any,
    lambda_sft: float = DEFAULT_LAMBDA_SFT,
    token_mask: Optional[Any] = None,
) -> dict[str, Any]:
    """L = (1-lambda_sft)*KL_reverse(student||teacher_topK) + lambda_sft*L_sft."""
    if not (0.0 <= float(lambda_sft) <= 1.0):
        raise ValueError("lambda_sft must be in [0,1]")
    kl = sparse_topk_reverse_kl_np(student_logits, teacher_topk_indices, teacher_topk_logprobs, token_mask=token_mask)
    sft = sft_cross_entropy_np(student_logits, target_ids, token_mask=token_mask)
    lam = float(lambda_sft)
    loss = (1.0 - lam) * float(kl["loss"]) + lam * float(sft["loss"])
    return {
        "loss": loss,
        "kl_reverse": float(kl["loss"]),
        "sft_ce": float(sft["loss"]),
        "lambda_sft": lam,
        "token_count": int(kl["token_count"]),
    }

# ─── MLX helpers (only imported/used inside GPU stages) ─────────────────────

def _require_mlx():
    try:
        import mlx.core as mx  # noqa
        import mlx.nn as nn  # noqa
        import mlx.optimizers as optim  # noqa
        import living_mind.brain  # noqa: F401 - registers custom qwen4_moe MLX model class
        from mlx_lm import load as mlx_load  # noqa
        from mlx_lm import generate as mlx_generate  # noqa
    except Exception as e:
        raise RuntimeError(
            "MLX/mlx_lm is required for GPU stages. Use --dry-run/--smoke-test for CPU-only checks."
        ) from e


def _load_model_and_tokenizer(model_path: str):
    _require_mlx()
    import living_mind.brain  # noqa: F401 - registers custom qwen4_moe MLX model class
    from mlx_lm import load as mlx_load
    model, tokenizer = mlx_load(model_path)
    return model, tokenizer


def _apply_chat(tokenizer, system_prompt: str, user_prompt: str) -> str:
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"


def _encode(tokenizer, text: str):
    import mlx.core as mx
    ids = tokenizer.encode(text)
    return mx.array(ids, dtype=mx.int32)


def _generate_one(model, tokenizer, prompt_text: str, max_tokens: int = 256, temp: float = 0.7) -> dict[str, Any]:
    """Generate one rollout. Returns text + token ids + truncation telemetry."""
    _require_mlx()
    from mlx_lm import generate as mlx_generate
    from mlx_lm.sample_utils import make_sampler
    out = mlx_generate(
        model,
        tokenizer,
        prompt=prompt_text,
        max_tokens=max_tokens,
        sampler=make_sampler(temp=temp),
    )
    # mlx_lm.generate returns string in recent versions
    text = out if isinstance(out, str) else str(out)
    token_ids = tokenizer.encode(text)
    truncated = len(token_ids) >= max_tokens
    telemetry = "[LM-TRUNC]" if truncated else "[LM-OK]"
    return {
        "text": text,
        "token_ids": token_ids,
        "n_tokens": len(token_ids),
        "truncated": truncated,
        "telemetry": telemetry,
    }


def _make_prompt_cache(model):
    """Create KV cache for model (mlx_lm cache API compatibility)."""
    try:
        from mlx_lm.models.cache import make_prompt_cache
        return make_prompt_cache(model)
    except Exception:
        # fallback: no cache (slower but safe)
        return None


def _forward_logits(model, input_ids, cache=None):
    """Run forward pass returning logits (T,V) for last dim."""
    import mlx.core as mx
    if input_ids.ndim == 1:
        input_ids = input_ids[None, :]
    if cache is not None:
        out = model(input_ids, cache=cache)
    else:
        out = model(input_ids)
    # mlx_lm models usually return logits directly
    if isinstance(out, tuple):
        logits = out[0]
    else:
        logits = out
    # logits shape (B,T,V)
    return logits[0]


def _build_lora_model(model, num_layers: int = LORA_LAYERS):
    """Apply LoRA adapters to model using mlx_lm.tuner if available."""
    from mlx_lm.tuner.utils import linear_to_lora_layers
    lora_config = {
        "rank": LORA_RANK,
        "scale": LORA_SCALE,
        "dropout": LORA_DROPOUT,
        "keys": _lora_config()["lora_parameters"]["keys"],
    }
    # linear_to_lora_layers mutates model in place
    linear_to_lora_layers(model, num_layers, lora_config)
    return model


def _iter_lora_params(model):
    """Yield (name, param) for LoRA params."""
    for name, p in model.trainable_parameters().items():
        yield name, p


def _save_adapter_npz_and_safetensors(model, adapter_dir: Path):
    """Save adapter weights in MLX safetensors then pack INT8."""
    import mlx.core as mx
    from living_mind.cartridge_codec import save_cartridge_int8

    adapter_dir.mkdir(parents=True, exist_ok=True)
    # Collect trainable (LoRA) params
    adapter_weights = dict(model.trainable_parameters())
    # Flatten nested dicts from mlx
    flat: dict[str, Any] = {}

    def _flatten(prefix, obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                _flatten(f"{prefix}.{k}" if prefix else k, v)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _flatten(f"{prefix}.{i}", v)
        else:
            flat[prefix] = obj

    _flatten("", adapter_weights)
    # Keep only lora tensors
    lora_only = {k: v for k, v in flat.items() if "lora_" in k}
    if not lora_only:
        # Some mlx versions name differently; fall back to all trainable
        lora_only = flat
    if not lora_only:
        raise RuntimeError("No LoRA parameters found to save")

    # Save FP16 first (mlx_lm compatible)
    fp_path = adapter_dir / "adapters.safetensors"
    mx.save_safetensors(str(fp_path), lora_only)

    # Save config
    cfg = _lora_config()
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2))

    # Pack INT8
    pack_info = save_cartridge_int8(lora_only, adapter_dir, keep_fp16=False)
    return pack_info, lora_only

# ─── Stage 1: Rollouts ───────────────────────────────────────────────────────

def stage_rollouts(
    model_path: str,
    deck_path: Path,
    cache_dir: Path,
    k: int = DEFAULT_K_ROLLOUTS,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    seed: int = SEED,
    limit: Optional[int] = None,
) -> Path:
    """Generate k student rollouts per deck prompt under stripped prompt."""
    from living_mind.gpu_lease import OneModelGPULease

    bench = load_bench_builder()
    stripped_system = bench.build_stripped_system_prompt()
    rows = load_deck_rows(deck_path)
    if limit is not None:
        rows = rows[: max(0, int(limit))]
    out_path = cache_dir / "rollouts.jsonl"
    cache_dir.mkdir(parents=True, exist_ok=True)

    lease = OneModelGPULease()
    with lease.acquire(role="opcd_v2_rollouts", model_id=model_path, timeout_s=300):
        set_seed(seed)
        model, tokenizer = _load_model_and_tokenizer(model_path)
        n = 0
        with out_path.open("w", encoding="utf-8") as f:
            for i, row in enumerate(rows):
                prompt = row["prompt"]
                prompt_text = _apply_chat(tokenizer, stripped_system, prompt)
                for r in range(k):
                    gen = _generate_one(model, tokenizer, prompt_text, max_tokens=max_new_tokens, temp=temperature)
                    rec = {
                        "id": f"{i:05d}_{r}",
                        "deck_index": i,
                        "rollout_index": r,
                        "prompt": prompt,
                        "category": row.get("category"),
                        "completion_gold": row.get("completion"),
                        "stripped_system_prompt": stripped_system,
                        "student_rollout": gen["text"],
                        "student_token_ids": gen["token_ids"],
                        "student_n_tokens": gen["n_tokens"],
                        "truncated": gen["truncated"],
                        "telemetry": gen["telemetry"],
                        "max_new_tokens": max_new_tokens,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
                if (i + 1) % 25 == 0:
                    print(f"[rollouts] {i+1}/{len(rows)} prompts, {n} rollouts")
        # explicit release
        del model, tokenizer
        gc.collect()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass
    print(f"[rollouts] wrote {n} rollouts to {out_path}")
    return out_path


# ─── Stage 2: Teacher scoring (sparse top-K) ─────────────────────────────────

def _clone_cache(cache):
    """Best-effort clone of mlx_lm KV cache list."""
    if cache is None:
        return None
    try:
        import mlx.core as mx
        cloned = []
        for c in cache:
            if hasattr(c, "state"):
                st = c.state
                # state may be arrays or tuples
                if isinstance(st, tuple):
                    new_st = tuple(mx.array(x) for x in st)
                elif isinstance(st, list):
                    new_st = [mx.array(x) for x in st]
                else:
                    new_st = mx.array(st)
                # create same type
                new_c = c.__class__()
                if hasattr(new_c, "state"):
                    new_c.state = new_st
                else:
                    # fallback: mutate via meta_state
                    cloned = None
                    break
                if hasattr(c, "offset"):
                    new_c.offset = c.offset
                cloned.append(new_c)
            else:
                cloned = None
                break
        return cloned
    except Exception:
        return None


def stage_teacher_score(
    model_path: str,
    cache_dir: Path,
    top_k: int = TOP_K,
    max_scored_tokens: int = 256,
    seed: int = SEED,
) -> Path:
    """Score student rollouts under bloated teacher prompt and save sparse top-K to npz."""
    from living_mind.gpu_lease import OneModelGPULease
    import numpy as np

    bench = load_bench_builder()
    bloated_system = bench.build_bloated_system_prompt()
    rollouts_path = cache_dir / "rollouts.jsonl"
    if not rollouts_path.exists():
        raise FileNotFoundError(f"Missing rollouts cache: {rollouts_path}")
    rollouts = [json.loads(l) for l in rollouts_path.read_text().splitlines() if l.strip()]
    if not rollouts:
        raise ValueError("No rollouts to score")

    out_npz = cache_dir / "teacher_topk.npz"
    meta_path = cache_dir / "teacher_topk.meta.jsonl"
    cache_dir.mkdir(parents=True, exist_ok=True)

    lease = OneModelGPULease()
    with lease.acquire(role="opcd_v2_teacher", model_id=model_path, timeout_s=300):
        set_seed(seed)
        model, tokenizer = _load_model_and_tokenizer(model_path)

        # Build prefix KV cache ONCE for the bloated teacher system prompt.
        # Prefill the shared system prefix once, then clone cache per rollout and
        # only run the suffix (user+assistant+completion delta) through the model.
        system_prefix_text = ""
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                system_prefix_text = tokenizer.apply_chat_template(
                    [{"role": "system", "content": bloated_system}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
            except Exception:
                system_prefix_text = bloated_system
        else:
            system_prefix_text = f"System: {bloated_system}\n"
        system_prefix_ids = tokenizer.encode(system_prefix_text)
        base_cache = _make_prompt_cache(model)
        if base_cache is not None and len(system_prefix_ids) > 0:
            import mlx.core as mx
            # Prefill system prefix once.
            _ = _forward_logits(model, mx.array(system_prefix_ids, dtype=mx.int32), cache=base_cache)
            try:
                mx.eval([c.state for c in base_cache if hasattr(c, "state")])
            except Exception:
                pass

        all_indices = []
        all_logprobs = []
        all_target_ids = []
        all_token_masks = []
        meta_rows = []
        offset = 0

        for rec in rollouts:
            prompt = rec["prompt"]
            student_text = rec.get("student_rollout", "")
            # teacher sees bloated system + same user prompt + student rollout as completion
            teacher_prefix_text = _apply_chat(tokenizer, bloated_system, prompt)
            full_text = teacher_prefix_text + student_text

            prefix_ids = tokenizer.encode(teacher_prefix_text)
            full_ids = tokenizer.encode(full_text)
            # target tokens are the student rollout tokens in the full sequence
            # score positions corresponding to completion tokens
            if len(full_ids) <= len(prefix_ids):
                continue
            # cap scored tokens
            max_total = len(prefix_ids) + min(max_scored_tokens, len(full_ids) - len(prefix_ids))
            full_ids = full_ids[:max_total]
            comp_ids = full_ids[len(prefix_ids):]
            if len(comp_ids) < 1:
                continue

            import mlx.core as mx
            # Reuse bloated system-prefix KV cache when the tokenized prefix matches.
            can_reuse = (
                base_cache is not None
                and len(system_prefix_ids) > 0
                and len(full_ids) >= len(system_prefix_ids)
                and full_ids[: len(system_prefix_ids)] == system_prefix_ids
            )
            if can_reuse:
                cache = _clone_cache(base_cache)
                if cache is None:
                    cache = _make_prompt_cache(model)
                    suffix_ids = full_ids
                    suffix_start = 0
                else:
                    suffix_ids = full_ids[len(system_prefix_ids):]
                    suffix_start = len(system_prefix_ids)
                if len(suffix_ids) == 0:
                    continue
                logits_suffix = _forward_logits(model, mx.array(suffix_ids, dtype=mx.int32), cache=cache)  # (S,V)
                # Build full-length logits view by position via offset mapping.
                # We only need completion positions: start is in full coordinates.
                start = len(prefix_ids) - 1
                # score_logits[k] must predict comp_ids[k]
                local_start = start - suffix_start
                local_end = local_start + len(comp_ids)
                if local_start < 0 or local_end > logits_suffix.shape[0]:
                    # Fallback to full forward if alignment is unexpected.
                    logits = _forward_logits(model, mx.array(full_ids, dtype=mx.int32), cache=None)
                    score_logits = logits[start : start + len(comp_ids)]
                else:
                    score_logits = logits_suffix[local_start:local_end]
            else:
                input_ids = mx.array(full_ids, dtype=mx.int32)
                logits = _forward_logits(model, input_ids, cache=None)  # (T,V)
                start = len(prefix_ids) - 1
                score_logits = logits[start : start + len(comp_ids)]  # (C, V)

            target = np.array(comp_ids, dtype=np.int64)  # (C,)
            if score_logits.shape[0] != target.shape[0]:
                n = min(score_logits.shape[0], target.shape[0])
                score_logits = score_logits[:n]
                target = target[:n]
            if target.shape[0] == 0:
                continue

            # topK sparse teacher logprobs
            sl = log_softmax_np(np.array(score_logits.astype(mx.float32)), axis=-1)  # (T,V)
            k = min(top_k, sl.shape[-1])
            top_idx = np.argpartition(-sl, kth=k - 1, axis=-1)[:, :k]
            # sort topk by score desc
            row = np.arange(sl.shape[0])[:, None]
            top_vals = sl[row, top_idx]
            order = np.argsort(-top_vals, axis=-1)
            top_idx = top_idx[row, order].astype(np.int32)
            top_vals = top_vals[row, order].astype(np.float16)

            mask = np.ones((target.shape[0],), dtype=np.uint8)

            all_indices.append(top_idx)
            all_logprobs.append(top_vals)
            all_target_ids.append(target.astype(np.int32))
            all_token_masks.append(mask)
            meta_rows.append({
                "id": rec["id"],
                "deck_index": rec.get("deck_index"),
                "rollout_index": rec.get("rollout_index"),
                "prompt": prompt,
                "category": rec.get("category"),
                "n_scored_tokens": int(target.shape[0]),
                "offset": offset,
            })
            offset += int(target.shape[0])

            if len(meta_rows) % 25 == 0:
                print(f"[teacher] scored {len(meta_rows)}/{len(rollouts)} rollouts, tokens={offset}")

        if not all_indices:
            raise RuntimeError("No teacher-scored samples produced")

        np.savez_compressed(
            out_npz,
            indices=np.concatenate(all_indices, axis=0),
            logprobs=np.concatenate(all_logprobs, axis=0),
            target_ids=np.concatenate(all_target_ids, axis=0),
            token_mask=np.concatenate(all_token_masks, axis=0),
        )
        with meta_path.open("w", encoding="utf-8") as f:
            for mr in meta_rows:
                f.write(json.dumps(mr, ensure_ascii=False) + "\n")

        del model, tokenizer, prefix_cache_by_prompt
        gc.collect()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    size_mb = out_npz.stat().st_size / (1024 * 1024)
    print(f"[teacher] wrote {out_npz} ({size_mb:.2f} MB), rows={len(meta_rows)}, tokens={offset}")
    return out_npz

# ─── MLX loss (for training) ────────────────────────────────────────────────

def sparse_topk_reverse_kl_mx(student_logits, teacher_topk_indices, teacher_topk_logprobs, token_mask=None):
    """MLX version of sparse top-K reverse KL on renormalized topK support."""
    import mlx.core as mx
    # student_logits: (T,V), teacher_topk_indices/logprobs: (T,K)
    s_lp_full = student_logits - mx.logsumexp(student_logits, axis=-1, keepdims=True)
    row = mx.arange(student_logits.shape[0])[:, None]
    idx = teacher_topk_indices.astype(mx.int32)
    s_lp_k = s_lp_full[row, idx]
    s_lp_k_norm = s_lp_k - mx.logsumexp(s_lp_k, axis=-1, keepdims=True)
    t_lp_norm = teacher_topk_logprobs.astype(mx.float32) - mx.logsumexp(teacher_topk_logprobs.astype(mx.float32), axis=-1, keepdims=True)
    p_s = mx.exp(s_lp_k_norm)
    per_token = mx.sum(p_s * (s_lp_k_norm - t_lp_norm), axis=-1)
    if token_mask is not None:
        mask = token_mask.astype(mx.float32).reshape(-1)
        denom = mx.sum(mask)
        loss = mx.sum(per_token * mask) / mx.maximum(denom, 1.0)
    else:
        loss = mx.mean(per_token)
    return loss


def sft_cross_entropy_mx(student_logits, target_ids, token_mask=None):
    import mlx.core as mx
    lp = student_logits - mx.logsumexp(student_logits, axis=-1, keepdims=True)
    row = mx.arange(student_logits.shape[0])
    targets = target_ids.astype(mx.int32)
    nll = -lp[row, targets]
    if token_mask is not None:
        mask = token_mask.astype(mx.float32).reshape(-1)
        denom = mx.sum(mask)
        loss = mx.sum(nll * mask) / mx.maximum(denom, 1.0)
    else:
        loss = mx.mean(nll)
    return loss


# ─── Stage 3: Train ─────────────────────────────────────────────────────────

def _write_lobe_meta(meta_path: Path) -> None:
    """Domain guard: dsh_harness_core only for harness/tool-call prompts."""
    meta = {
        "lobe_id": "dsh_harness_core",
        "version": "v2",
        "domain": "harness_tool_calling",
        "lobe_class": "harness_skill",
        "domain_cues": [
            "tool_call",
            "function_call",
            "tool call",
            "function call",
            "lm_route_lobes",
            "lm_vault_search",
            "lm_verify_quotes",
            "lm_memorize",
            "lm_manage_lobes",
            "lm_run_sleep_study",
            "read_file",
            "write_file",
            "edit_file",
            "run_command",
            "harness",
        ],
        "exclude_cues": [
            "bible",
            "scripture",
            "poetry",
            "translation",
            "creative writing",
        ],
        "description": "Distilled DeepSeek Harness system prompt + tool schema/router policy. Tool-call selection/abstention only.",
        "activation": {
            "mode": "explicit_or_tool_router_only",
            "never_auto_activate_for": [
                "bible", "scripture", "academic", "math", "science", "casual_chat", "general_knowledge",
                "creative_writing", "translation", "poetry"
            ],
            "activate_only_when": [
                "user_or_system_requests_harness_tool_calling",
                "prompt_contains_tool_schema_or_function_call_contract",
                "explicit_lobe_request:dsh_harness_core"
            ],
            "keywords": ["tool_call", "function_call", "lm_route_lobes", "lm_vault_search", "lm_verify_quotes", "lm_manage_lobes", "lm_memorize", "lm_run_sleep_study"]
        },
        "training": {
            "method": "OPCD_reverse_KL_topK_plus_SFT_anchor",
            "rank": LORA_RANK,
            "scale": LORA_SCALE,
            "pack_sequences": False,
        }
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")


def _build_prefix_completion_sample(tokenizer, system_prompt: str, prompt: str, completion: str, max_train_tokens: int):
    """Build (input_ids, target_ids, token_mask) for completion-only loss."""
    prefix = _apply_chat(tokenizer, system_prompt, prompt)
    full = prefix + completion
    prefix_ids = tokenizer.encode(prefix)
    full_ids = tokenizer.encode(full)
    if len(full_ids) <= len(prefix_ids):
        return None
    if len(full_ids) > max_train_tokens:
        full_ids = full_ids[:max_train_tokens]
    comp_len = len(full_ids) - len(prefix_ids)
    if comp_len < 1:
        return None
    inp = full_ids[:-1]
    tgt = full_ids[1:]
    mask = [0.0] * len(tgt)
    start = max(0, len(prefix_ids) - 1)
    # Include the final completion token (no off-by-one drop).
    end = min(len(tgt), start + comp_len)
    for i in range(start, end):
        mask[i] = 1.0
    if sum(mask) <= 0:
        return None
    return inp, tgt, mask


def stage_train(
    model_path: str,
    cache_dir: Path,
    adapter_dir: Path,
    meta_path: Path,
    mode: str = "opcd",
    lambda_sft: float = DEFAULT_LAMBDA_SFT,
    lr: float = LEARNING_RATE,
    steps: int = 200,
    batch_size: int = 1,
    seed: int = SEED,
    max_train_tokens: int = MAX_SEQ_LENGTH,
    deck_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Train rank-16 LoRA on cached teacher top-K (opcd) or SFT baseline."""
    from living_mind.gpu_lease import OneModelGPULease
    import numpy as np

    if mode not in ("opcd", "sft"):
        raise ValueError("mode must be 'opcd' or 'sft'")
    if batch_size != 1:
        # pack_sequences=False and memory safety
        print(f"[train] forcing batch_size=1 (pack_sequences=False) (got {batch_size})")
        batch_size = 1

    rollouts_path = cache_dir / "rollouts.jsonl"
    npz_path = cache_dir / "teacher_topk.npz"
    meta_rows_path = cache_dir / "teacher_topk.meta.jsonl"

    rollouts: list[dict[str, Any]] = []
    if rollouts_path.exists():
        rollouts = [json.loads(l) for l in rollouts_path.read_text().splitlines() if l.strip()]

    deck_rows: list[dict[str, Any]] = []
    if deck_path is not None and Path(deck_path).exists():
        deck_rows = load_deck_rows(Path(deck_path))

    if mode == "sft":
        # Allow --mode sft --stage train to load directly from --deck without rollouts.jsonl.
        if deck_rows:
            deck_gold = [(r.get("prompt", ""), r.get("completion", "")) for r in deck_rows]
        elif rollouts:
            deck_gold = [(r.get("prompt", ""), r.get("completion_gold", "")) for r in rollouts]
        else:
            raise FileNotFoundError("SFT train requires --deck or existing rollouts.jsonl")
    else:
        if not rollouts:
            raise FileNotFoundError(f"Missing rollouts cache: {rollouts_path}")
        if not npz_path.exists() or not meta_rows_path.exists():
            raise FileNotFoundError("Missing teacher_topk.npz/meta.jsonl for opcd mode")

    teacher = None
    scored_meta: list[dict[str, Any]] = []
    if mode == "opcd":
        teacher = np.load(npz_path)
        scored_meta = [json.loads(l) for l in meta_rows_path.read_text().splitlines() if l.strip()]

    lease = OneModelGPULease()
    with lease.acquire(role="opcd_v2_train", model_id=model_path, timeout_s=300):
        set_seed(seed)
        import mlx.core as mx
        import mlx.optimizers as optim
        from mlx_lm.tuner.utils import linear_to_lora_layers
        from living_mind.brain import enable_training_grad_checkpoint
        from living_mind.gpu_lease import check_runtime_memory_guard, get_swap_used_mb

        swap_baseline_mb = get_swap_used_mb()
        model, tokenizer = _load_model_and_tokenizer(model_path)
        model.freeze()
        lora_config = {
            "rank": LORA_RANK,
            "scale": LORA_SCALE,
            "dropout": LORA_DROPOUT,
            "keys": _lora_config()["lora_parameters"]["keys"],
        }
        linear_to_lora_layers(model, LORA_LAYERS, lora_config)
        enable_training_grad_checkpoint(model)
        model.train()

        opt = optim.AdamW(learning_rate=lr)
        bench = load_bench_builder()
        stripped_system = bench.build_stripped_system_prompt()

        def loss_fn_opcd(mdl, kl_inp, kl_tgt, kl_topk_idx, kl_topk_lp, kl_mask, sft_inp, sft_tgt, sft_mask):
            # KL branch: condition student on stripped_prefix + rollout_tokens.
            kl_logits = _forward_logits(mdl, kl_inp, cache=None)
            kl_logits = kl_logits[: kl_tgt.shape[0], :]
            kl = sparse_topk_reverse_kl_mx(kl_logits, kl_topk_idx, kl_topk_lp, token_mask=kl_mask)
            # SFT anchor: condition on stripped_prefix + gold_completion (NOT rollout).
            sft_logits = _forward_logits(mdl, sft_inp, cache=None)
            sft_logits = sft_logits[: sft_tgt.shape[0], :]
            sft = sft_cross_entropy_mx(sft_logits, sft_tgt, token_mask=sft_mask)
            loss = (1.0 - lambda_sft) * kl + lambda_sft * sft
            return loss, (kl, sft)

        def loss_fn_sft(mdl, input_ids, target_ids, token_mask):
            logits = _forward_logits(mdl, input_ids, cache=None)
            T = target_ids.shape[0]
            sl = logits[:T, :]
            loss = sft_cross_entropy_mx(sl, target_ids, token_mask=token_mask)
            return loss, (loss, mx.array(0.0))

        import mlx.nn as nn
        loss_and_grad_opcd = nn.value_and_grad(model, loss_fn_opcd)
        loss_and_grad_sft = nn.value_and_grad(model, loss_fn_sft)

        losses = []
        # Build training samples
        if mode == "sft":
            samples = []
            for prompt, completion in deck_gold:
                if not prompt or not completion:
                    continue
                built = _build_prefix_completion_sample(
                    tokenizer, stripped_system, prompt, completion, max_train_tokens
                )
                if built is None:
                    continue
                inp, tgt, mask = built
                samples.append((mx.array(inp, dtype=mx.int32), mx.array(tgt, dtype=mx.int32), mx.array(mask, dtype=mx.float32)))
            if not samples:
                raise RuntimeError("No SFT samples built")
        else:
            # OPCD: use scored slices from npz by walking meta rows
            assert teacher is not None
            indices_arr = teacher["indices"]
            logprobs_arr = teacher["logprobs"]
            target_arr = teacher["target_ids"]
            mask_arr = teacher["token_mask"]
            rollouts_by_id = {str(r.get("id")): r for r in rollouts}
            samples = []
            cursor = 0
            for mr in scored_meta:
                n = int(mr["n_scored_tokens"])
                if n <= 0:
                    continue
                sl_idx = indices_arr[cursor:cursor + n]
                sl_lp = logprobs_arr[cursor:cursor + n]
                sl_tgt = target_arr[cursor:cursor + n]
                sl_mask = mask_arr[cursor:cursor + n]
                # Always advance cursor by n to avoid desync when n <= 1.
                cursor += n
                if n <= 1:
                    continue

                rec = rollouts_by_id.get(str(mr.get("id")))
                if rec is None:
                    continue
                prompt = rec.get("prompt", "")
                rollout_text = rec.get("student_rollout", "")
                gold_completion = rec.get("completion_gold", "")
                if not prompt or not rollout_text or not gold_completion:
                    continue

                # KL branch: stripped_prefix + rollout_tokens (masked to rollout tokens).
                kl_built = _build_prefix_completion_sample(
                    tokenizer, stripped_system, prompt, rollout_text, max_train_tokens
                )
                if kl_built is None:
                    continue
                kl_inp_ids, kl_tgt_ids, kl_tok_mask = kl_built
                # Align teacher sparse targets to the rollout completion positions.
                # Teacher saved one row per scored rollout token in order.
                comp_positions = [i for i, m in enumerate(kl_tok_mask) if m > 0]
                mpos = min(len(comp_positions), int(sl_idx.shape[0]))
                if mpos < 2:
                    continue
                comp_positions = comp_positions[:mpos]
                pos_arr = np.array(comp_positions, dtype=np.int32)
                kl_tgt_full = np.array(kl_tgt_ids, dtype=np.int32)
                kl_mask_arr = np.zeros((len(kl_tgt_ids),), dtype=np.float32)
                kl_mask_arr[pos_arr] = np.array(sl_mask[:mpos], dtype=np.float32)
                # Use teacher's saved target ids when available for exact alignment.
                kl_tgt_full[pos_arr] = np.array(sl_tgt[:mpos], dtype=np.int32)

                # SFT anchor: stripped_prefix + gold_completion (masked to gold completion tokens).
                sft_built = _build_prefix_completion_sample(
                    tokenizer, stripped_system, prompt, gold_completion, max_train_tokens
                )
                if sft_built is None:
                    continue
                sft_inp_ids, sft_tgt_ids, sft_mask = sft_built

                samples.append((
                    mx.array(kl_inp_ids, dtype=mx.int32),
                    mx.array(kl_tgt_full, dtype=mx.int32),
                    mx.array(np.array(sl_idx[:mpos], dtype=np.int32)),
                    mx.array(np.array(sl_lp[:mpos], dtype=np.float32)),
                    mx.array(kl_mask_arr, dtype=mx.float32),
                    mx.array(sft_inp_ids, dtype=mx.int32),
                    mx.array(sft_tgt_ids, dtype=mx.int32),
                    mx.array(sft_mask, dtype=mx.float32),
                ))
            if not samples:
                raise RuntimeError("No OPCD samples built")

        rng = random.Random(seed)
        for step in range(steps):
            sample = samples[rng.randrange(len(samples))]
            if mode == "sft":
                inp, tgt, tm = sample
                (loss, aux), grads = loss_and_grad_sft(model, inp, tgt, tm)
            else:
                kl_inp, kl_tgt, ti, tl, kl_tm, sft_inp, sft_tgt, sft_tm = sample
                (loss, aux), grads = loss_and_grad_opcd(model, kl_inp, kl_tgt, ti, tl, kl_tm, sft_inp, sft_tgt, sft_tm)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
            loss_v = float(loss.item())
            losses.append(loss_v)
            if (step + 1) % 4 == 0:
                mx.clear_cache()
            if (step + 1) % 8 == 0:
                check_runtime_memory_guard(
                    swap_baseline_mb=swap_baseline_mb,
                    max_swap_delta_mb=2500.0,
                    min_disk_free_gb=2.0,
                    max_active_gb=44.0,
                    label=f"train_harness_opcd_v2_step_{step + 1}",
                )
            if (step + 1) % 20 == 0 or step == 0:
                if mode == "opcd":
                    kl_v = float(aux[0].item()); sft_v = float(aux[1].item())
                    print(f"[train] step {step+1}/{steps} loss={loss_v:.4f} kl={kl_v:.4f} sft={sft_v:.4f}", flush=True)
                else:
                    print(f"[train] step {step+1}/{steps} sft_loss={loss_v:.4f}", flush=True)

        model.eval()
        pack_info, lora_only = _save_adapter_npz_and_safetensors(model, adapter_dir)
        _write_lobe_meta(meta_path)

        result = {
            "mode": mode,
            "steps": steps,
            "lambda_sft": lambda_sft,
            "lr": lr,
            "rank": LORA_RANK,
            "n_samples": len(samples),
            "loss_start": float(losses[0]) if losses else None,
            "loss_end": float(losses[-1]) if losses else None,
            "loss_mean": float(sum(losses) / len(losses)) if losses else None,
            "adapter_dir": str(adapter_dir),
            "pack_info": pack_info,
            "meta_path": str(meta_path),
        }
        (adapter_dir / "train_result.json").write_text(json.dumps(result, indent=2))
        del model, tokenizer
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass

    print(f"[train] saved adapter to {adapter_dir} ({pack_info})")
    print(f"[train] wrote domain guard meta to {meta_path}")
    return result

# ─── Dry-run / smoke test (CPU only, no MLX model load) ─────────────────────

def run_smoke_test() -> dict[str, Any]:
    """CPU-only pure math check: no model load, no MLX imports required."""
    import numpy as np

    rng = np.random.default_rng(402)
    T, V, K = 12, 256, 64
    student_logits = rng.normal(size=(T, V)).astype(np.float32)
    # teacher prefers a specific token per position
    teacher_target = rng.integers(0, V, size=(T,), dtype=np.int64)
    # build topK that includes target
    topk_idx = np.zeros((T, K), dtype=np.int64)
    topk_lp = np.full((T, K), -10.0, dtype=np.float32)
    for t in range(T):
        perm = rng.permutation(V)[:K]
        if teacher_target[t] not in perm:
            perm[0] = teacher_target[t]
        topk_idx[t] = perm
        # give high prob to target
        for j, tok in enumerate(perm):
            topk_lp[t, j] = -0.1 if tok == teacher_target[t] else -5.0 - 0.01 * j
    mask = np.ones((T,), dtype=np.float32)

    # 1) reverse KL basic
    kl = sparse_topk_reverse_kl_np(student_logits, topk_idx, topk_lp, token_mask=mask)
    assert np.isfinite(kl["loss"]), "KL loss not finite"
    assert kl["loss"] >= -1e-5, f"KL loss unexpectedly negative: {kl['loss']}"
    assert kl["token_count"] == T

    # 2) SFT CE basic
    sft = sft_cross_entropy_np(student_logits, teacher_target, token_mask=mask)
    assert np.isfinite(sft["loss"]), "SFT loss not finite"
    assert sft["loss"] >= 0.0
    assert sft["token_count"] == T

    # 3) combined
    combo = combined_opcd_loss_np(student_logits, topk_idx, topk_lp, teacher_target, lambda_sft=0.25, token_mask=mask)
    assert np.isfinite(combo["loss"])
    expected = 0.75 * kl["loss"] + 0.25 * sft["loss"]
    assert abs(combo["loss"] - expected) < 1e-4, (combo["loss"], expected)

    # 4) "gradient finiteness" proxy: finite-diff on a single logit param is finite
    eps = 1e-3
    logits2 = student_logits.copy()
    logits2[0, int(teacher_target[0])] += eps
    kl2 = sparse_topk_reverse_kl_np(logits2, topk_idx, topk_lp, token_mask=mask)
    fd_grad = (kl2["loss"] - kl["loss"]) / eps
    assert np.isfinite(fd_grad), "finite-diff gradient not finite"

    # 5) decreases toward teacher distribution: when student matches teacher topK, KL should drop
    student_match = np.full((T, V), -20.0, dtype=np.float32)
    for t in range(T):
        for j in range(K):
            student_match[t, int(topk_idx[t, j])] = float(topk_lp[t, j])
    kl_match = sparse_topk_reverse_kl_np(student_match, topk_idx, topk_lp, token_mask=mask)
    assert kl_match["loss"] < kl["loss"], f"KL did not decrease toward teacher: {kl_match['loss']} !< {kl['loss']}"
    assert kl_match["loss"] < 1e-3, f"Matched-student KL should be ~0, got {kl_match['loss']}"

    # 6) SFT decreases when logits favor target
    student_sft_good = np.full((T, V), -10.0, dtype=np.float32)
    for t in range(T):
        student_sft_good[t, int(teacher_target[t])] = 10.0
    sft_good = sft_cross_entropy_np(student_sft_good, teacher_target, token_mask=mask)
    assert sft_good["loss"] < sft["loss"]

    # 7) no NaN/Inf on edge masks
    mask0 = np.zeros((T,), dtype=np.float32)
    kl0 = sparse_topk_reverse_kl_np(student_logits, topk_idx, topk_lp, token_mask=mask0)
    assert np.isfinite(kl0["loss"])

    return {
        "ok": True,
        "kl_random": kl["loss"],
        "kl_matched": kl_match["loss"],
        "sft_random": sft["loss"],
        "sft_good": sft_good["loss"],
        "combined": combo["loss"],
        "finite_diff_grad": float(fd_grad),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="W402 Two-Pass Offline-Cached OPCD + SFT anchor trainer (MLX)")
    ap.add_argument("--stage", choices=["rollouts", "teacher", "train", "all"], default="all")
    ap.add_argument("--mode", choices=["opcd", "sft"], default="opcd")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Base MLX model path/id")
    ap.add_argument("--deck", default=str(DEFAULT_DECK))
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--adapter-dir", default=str(DEFAULT_ADAPTER_DIR))
    ap.add_argument("--meta-path", default=str(DEFAULT_META_PATH))
    ap.add_argument("--k-rollouts", type=int, default=DEFAULT_K_ROLLOUTS)
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--lambda-sft", type=float, default=DEFAULT_LAMBDA_SFT)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="CPU-only pure math smoke test; no model load")
    ap.add_argument("--smoke-test", action="store_true", help="Alias for --dry-run")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    if args.dry_run or args.smoke_test:
        res = run_smoke_test()
        print("OPCD v2 dry-run/smoke-test (CPU only, 0.0 GB GPU)")
        print(json.dumps(res, indent=2))
        print("PASS: pure math OK (finite, no NaN/Inf, decreases toward teacher)")
        return 0

    deck_path = Path(args.deck)
    cache_dir = Path(args.cache_dir)
    adapter_dir = Path(args.adapter_dir)
    meta_path = Path(args.meta_path)

    if args.stage in ("rollouts", "all"):
        stage_rollouts(
            model_path=args.model,
            deck_path=deck_path,
            cache_dir=cache_dir,
            k=args.k_rollouts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            seed=args.seed,
            limit=args.limit,
        )

    if args.stage in ("teacher", "all"):
        if args.mode == "sft":
            print("[teacher] skipped (mode=sft)")
        else:
            stage_teacher_score(
                model_path=args.model,
                cache_dir=cache_dir,
                top_k=args.top_k,
                seed=args.seed,
            )

    if args.stage in ("train", "all"):
        result = stage_train(
            model_path=args.model,
            cache_dir=cache_dir,
            adapter_dir=adapter_dir,
            meta_path=meta_path,
            mode=args.mode,
            lambda_sft=args.lambda_sft,
            lr=args.lr,
            steps=args.steps,
            seed=args.seed,
            deck_path=deck_path,
        )
        print(json.dumps({k: v for k, v in result.items() if k != "pack_info"}, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
