#!/usr/bin/env python3
"""
CLI Architecture X-Ray Inspector (CPU-only, zero GPU needed):
Inspects every sealed Book Lobe's per-layer weight-delta energy (||scale * B @ A|| proxy),
module activation distribution (MLP vs Full-Attention), and runs live Router X-Ray traces!
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

from safetensors import safe_open

from living_mind.config import LOBES_DIR
from living_mind.router import GuardedLobeRouter
from living_mind.vault import ExactVault


def inspect_lobe_cpu(book_id: str) -> dict:
    adir = LOBES_DIR / book_id / "adapters"
    sfile = adir / "adapters.safetensors"
    cfile = adir / "adapter_config.json"
    cfg = json.loads(cfile.read_text()) if cfile.exists() else {}
    scale = float(cfg.get("lora_parameters", {}).get("scale", 16.0))
    rank = int(cfg.get("lora_parameters", {}).get("rank", 16))
    pairs: dict[str, dict[str, float]] = {}
    total_params = 0
    with safe_open(str(sfile), framework="numpy") as f:
        for k in f.keys():
            arr = f.get_tensor(k).astype("float32")
            total_params += int(arr.size)
            prefix, leaf = k.rsplit(".", 1)
            pairs.setdefault(prefix, {})[leaf] = math.sqrt(float((arr * arr).sum()))

    layers: dict[int, dict] = {}
    modules: dict[str, float] = {}
    for prefix, norms in pairs.items():
        m = re.search(r"layers\.(\d+)\.(.+)", prefix)
        l_idx = int(m.group(1)) if m else -1
        mod = m.group(2) if m else prefix
        energy = scale * norms.get("lora_a", 0.0) * norms.get("lora_b", 0.0)
        modules[mod] = modules.get(mod, 0.0) + energy
        row = layers.setdefault(l_idx, {"layer": l_idx, "total": 0.0, "mlp": 0.0, "attn": 0.0})
        row["total"] += energy
        if "mlp" in mod:
            row["mlp"] += energy
        else:
            row["attn"] += energy

    return {
        "book_id": book_id,
        "rank": rank,
        "scale": scale,
        "params_m": round(total_params / 1e6, 2),
        "size_mb": round(sfile.stat().st_size / (1024 * 1024), 2),
        "keys": cfg.get("lora_parameters", {}).get("keys", []),
        "modules": sorted(modules.items(), key=lambda kv: kv[1], reverse=True),
        "layers": sorted(layers.values(), key=lambda x: x["layer"]),
    }


def main() -> None:
    vault = ExactVault()
    router = GuardedLobeRouter(vault)
    trained = router.available_trained_lobes()

    print("=== LIVING MIND · ARCHITECTURE X-RAY ===")
    print(f"Sealed lobes on disk: {len(trained)}\n")

    for bid in trained:
        info = inspect_lobe_cpu(bid)
        print(f"LOBE: {bid} | {info['params_m']}M params ({info['size_mb']} MB) | rank={info['rank']} scale={info['scale']}")
        print("  Target Projections:", ", ".join(info["keys"]) or "(all)")
        print("  Module Weight Energy (top -> bottom):")
        for mod, e in info["modules"]:
            print(f"    {mod:<22} {e:8.3f}")
        max_e = max((l["total"] for l in info["layers"]), default=1.0)
        print("  Per-Layer Weight Energy Heatmap:")
        for l in info["layers"]:
            bar = "█" * int(round((l["total"] / max_e) * 28))
            print(f"    L{l['layer']:02d} | {bar:<28} | total={l['total']:6.2f} (mlp={l['mlp']:6.2f}, attn={l['attn']:5.2f})")
        print()

    queries = sys.argv[1:] or [
        "Who built the Glass Spire and what is the Prism Key tuned to?",
        "What is the Najdorf Variation in the Sicilian Defense?",
        "Compare the Null Core beneath the Glass Spire with the London System pawn pyramid.",
        "Write a haiku about rain.",
    ]
    print("=== ROUTER X-RAY DECISION TRACES ===")
    for q in queries:
        r = router.route(q)
        print(f"\nQuery: {q}")
        print(f"  Mode={r.mode} | Latency={r.route_ms} ms CPU | Threshold={r.threshold}")
        for c in r.all_candidates or []:
            print(
                f"    [{c['state']:<6}] {c['book_id']:<44} total={c['total_score']:.3f} "
                f"(title={c['title_score']:.2f}, ent={c['entity_score']:.2f}, sem={c['semantic_score']:.2f}) "
                f"signals={c['reasons']}"
            )


if __name__ == "__main__":
    main()
