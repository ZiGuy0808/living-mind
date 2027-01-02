#!/usr/bin/env python3
"""Probe Qwen4 hybrid cache (ArraysCache/KVCache) prompt-cache save/load fidelity.

GPU mode (run later by Antigravity):
  - Loads Qwen 4 35B-A3B under OneModelGPULease
  - Inspects cache layer types (ArraysCache vs KVCache counts)
  - Runs a 512-token prefix, saves prompt cache, reloads it, compares next-token logits
  - Writes JSON verdict to results/qwen4_hybrid_cache_probe.json

CPU mode:
  - --dry-run performs a mock check with no MLX/model loading (0.0 GB GPU).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "mlx-community/Qwen3.5-35B-A3B-4bit"  # Qwen4 35B-A3B hybrid (project default name may vary)
DEFAULT_OUT = REPO_ROOT / "results" / "qwen4_hybrid_cache_probe.json"


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _topk_indices(values: list[float], k: int = 5) -> list[int]:
    return [i for i, _ in sorted(enumerate(values), key=lambda t: t[1], reverse=True)[:k]]


def _mock_verdict(out_path: Path) -> dict[str, Any]:
    # Deterministic mock payload proving the script's report shape/logic.
    ref = [0.1, -0.2, 0.3, 4.0, 0.5, -1.0, 0.7, 0.0]
    restored = [0.1001, -0.1999, 0.3002, 3.9998, 0.5001, -1.0002, 0.7001, 0.0000]
    max_abs = max(abs(x - y) for x, y in zip(ref, restored))
    cos = _cosine(ref, restored)
    top5_match = _topk_indices(ref, 5) == _topk_indices(restored, 5)
    return {
        "status": "dry_run_mock",
        "model": "MOCK",
        "prefix_tokens": 512,
        "cache_types": {"ArraysCache": 27, "KVCache": 9},
        "cache_type_counts": {"ArraysCache": 27, "KVCache": 9, "total": 36},
        "max_abs_logit_diff": max_abs,
        "cosine_similarity": cos,
        "top5_token_match": top5_match,
        "top5_ref": _topk_indices(ref, 5),
        "top5_restored": _topk_indices(restored, 5),
        "pass": bool(max_abs < 1e-2 and cos > 0.9999 and top5_match),
        "out_path": str(out_path),
        "notes": "CPU-only dry-run mock; no MLX model loaded.",
    }


def _inspect_cache_types(cache: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    items = cache if isinstance(cache, (list, tuple)) else [cache]
    for c in items:
        name = type(c).__name__
        counts[name] = counts.get(name, 0) + 1
    counts["total"] = len(items)
    return counts


def _run_gpu_probe(args: argparse.Namespace) -> dict[str, Any]:
    # Lazy imports (GPU path only)
    import mlx.core as mx
    import living_mind.brain  # noqa: F401 - registers custom qwen4_moe MLX model class
    from mlx_lm import load
    from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache, save_prompt_cache

    from living_mind.gpu_lease import OneModelGPULease

    model_path = args.model
    out_path = Path(args.out)
    prompt_cache_path = Path(args.cache_path)
    prompt_cache_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lease = OneModelGPULease()
    with lease.acquire(role="probe_qwen4_hybrid_cache", model_id=model_path, timeout_s=args.lease_timeout):
        model, tokenizer = load(model_path)
        cache = make_prompt_cache(model)

        # Build a deterministic prefix and a single probe token (next token after prefix)
        base_text = (
            "Veridian orbital shipyard archive calibration probe. "
            "This prefix exists only to measure prompt-cache fidelity across hybrid cache layers. "
        )
        text = (base_text * 200).strip()
        tokens = tokenizer.encode(text)
        needed = args.prefix_tokens + 1
        if len(tokens) < needed:
            raise RuntimeError(f"tokenizer produced only {len(tokens)} tokens, need {needed}")
        prefix = mx.array([tokens[: args.prefix_tokens]])
        probe_tok = mx.array([[tokens[args.prefix_tokens]]])

        # Prefill prefix into live cache
        prefill_logits = model(prefix, cache=cache)
        mx.eval(prefill_logits)

        cache_type_counts = _inspect_cache_types(cache)

        # Save prompt cache, then reload into a fresh cache structure
        save_prompt_cache(str(prompt_cache_path), cache, metadata={"model": str(model_path), "prefix_tokens": str(args.prefix_tokens)})
        restored_cache = load_prompt_cache(str(prompt_cache_path))

        # Compare next-token logits from the SAME single probe token against both caches.
        # Do NOT re-feed the prefix into restored_cache.
        logits_live = model(probe_tok, cache=cache)
        logits_restored = model(probe_tok, cache=restored_cache)
        if hasattr(logits_live, "shape") and len(logits_live.shape) == 3:
            next_live = logits_live[0, -1, :]
        else:
            next_live = logits_live[-1, :]
        if hasattr(logits_restored, "shape") and len(logits_restored.shape) == 3:
            next_restored = logits_restored[0, -1, :]
        else:
            next_restored = logits_restored[-1, :]
        mx.eval(next_live, next_restored)
        live_vec = next_live.astype(mx.float32).tolist()
        restored_vec = next_restored.astype(mx.float32).tolist()

        max_abs = max(abs(a - b) for a, b in zip(live_vec, restored_vec))
        cos = _cosine(live_vec, restored_vec)
        top5_ref = _topk_indices(live_vec, 5)
        top5_restored = _topk_indices(restored_vec, 5)
        top5_match = top5_ref == top5_restored

        verdict = {
            "status": "ok",
            "model": model_path,
            "prefix_tokens": args.prefix_tokens,
            "probe_token_id": int(tokens[args.prefix_tokens]),
            "cache_types": {k: v for k, v in cache_type_counts.items() if k != "total"},
            "cache_type_counts": cache_type_counts,
            "max_abs_logit_diff": max_abs,
            "cosine_similarity": cos,
            "top5_token_match": top5_match,
            "top5_ref": top5_ref,
            "top5_restored": top5_restored,
            "pass": bool(max_abs < 1e-3 and cos > 0.999999 and top5_match),
            "out_path": str(out_path),
            "cache_path": str(prompt_cache_path),
            "notes": "Prefilled prefix into cache, saved+reloaded prompt cache, then compared next-token logits for a single probe token (no prefix re-feed into restored cache).",
        }
        # flush
        del model, tokenizer, cache, restored_cache, logits_live, logits_restored, next_live, next_restored
        mx.clear_cache()

    out_path.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    return verdict


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Probe Qwen4 hybrid prompt-cache save/load fidelity.")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Model path/id to load (GPU mode)")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="Output JSON verdict path")
    p.add_argument("--cache-path", default="/tmp/qwen4_hybrid_prompt_cache.safetensors", help="Prompt cache save path")
    p.add_argument("--prefix-tokens", type=int, default=512, help="Prefix length to probe")
    p.add_argument("--lease-timeout", type=float, default=120.0, help="GPU lease timeout seconds")
    p.add_argument("--dry-run", action="store_true", help="CPU-only mock check (no MLX/model load)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.out)
    if args.dry_run:
        verdict = _mock_verdict(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(verdict, indent=2))
        print("DRY RUN OK")
        return

    verdict = _run_gpu_probe(args)
    print(json.dumps(verdict, indent=2))
    print("PROBE OK" if verdict.get("pass") else "PROBE DONE (check verdict)")


if __name__ == "__main__":
    main()
