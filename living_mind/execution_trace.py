from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from .cartridge_codec import adapter_size_mb, adapter_weight_path, orthogonal_gain_normalize
from .config import DATA_DIR, LOBES_DIR

SKILL_PREFIXES = (
    "academic_",
    "coding_",
    "computer_science",
    "economics_",
    "engineering_",
    "psychology_",
    "history_",
    "law_",
    "medicine_",
    "agentic_",
    "aaa_",
    "game_",
    "chess_tactics",
    "macro_",
)


def classify_lobe(lobe_id: str, title: str = "", lobes_dir: Path = LOBES_DIR) -> str:
    """
    Canonical classifier shared across brain.py and execution_trace.py:
      - 'critic'       : lightweight behavior/reasoning critic (rank <= 6 or 'critic' in id/title)
      - 'skill'        : reasoning/coding/STEM skill adapter (stacks cleanly via L2-VP)
      - 'factual_book' : dense factual book/scripture cartridge (requires isolated 1.0 phase)
    """
    lid = lobe_id.lower()
    low = f"{lobe_id} {title}".lower()
    if "critic" in low:
        return "critic"
    ad_cfg = lobes_dir / lobe_id / "adapters" / "adapter_config.json"
    if ad_cfg.exists():
        try:
            cfg = json.loads(ad_cfg.read_text(encoding="utf-8"))
            explicit = cfg.get("lobe_class") or cfg.get("domain_type")
            if explicit in ("critic", "skill", "factual_book"):
                return str(explicit)
            if int(cfg.get("lora_parameters", {}).get("rank", 16)) <= 6:
                return "critic"
        except Exception:
            pass
    if any(lid.startswith(p) for p in SKILL_PREFIXES) or lid.endswith("_star"):
        return "skill"
    return "factual_book"


def choose_execution_mode(active_lobes: list[dict[str, Any]]) -> tuple[str, str]:
    """
    V5.5 Intelligent Spectral + Domain-Type Execution Mode Selector (<0.2 ms CPU):
      - 0 LoRAs -> 'base_only' (0 overhead on casual chat)
      - 1 LoRA  -> 'single_full' (full 1.0 weight, ~8 ms swap)
      - 2..3 pure orthogonal skills/critics (0 factual books, total_rank <= 48, max_rho < 0.35)
        -> 'skill_rank_stack' (L2 Variance-Preserving Simultaneous Rank-Stack in 1 pass!)
      - Any factual_book alongside other modules OR max_rho >= 0.35 OR >3 modules
        -> 'multiphase_sequential' (V5.5 Hybrid DAG: isolated 1.0 book phases + simultaneous skill stacks!)
    """
    if not active_lobes:
        return "base_only", "Stage-0 casual/abstention gate kept all adapters asleep (0 LoRAs woken)."
    if len(active_lobes) == 1:
        lid = active_lobes[0]["book_id"]
        cls = classify_lobe(lid)
        return "single_full", f"Single clear match '{lid}' ({cls}) loaded at full 1.0 weight."

    bids = [a["book_id"] for a in active_lobes]
    classes = [classify_lobe(b) for b in bids]
    factual_cnt = sum(1 for c in classes if c == "factual_book")
    skill_cnt = sum(1 for c in classes if c == "skill")

    total_rank = 0
    for b in bids:
        ad_cfg = LOBES_DIR / b / "adapters" / "adapter_config.json"
        r = 16
        if ad_cfg.exists():
            try:
                r = int(json.loads(ad_cfg.read_text(encoding="utf-8")).get("lora_parameters", {}).get("rank", 16))
            except Exception:
                pass
        total_rank += r

    _, max_rho = orthogonal_gain_normalize({b: 1.0 for b in bids}, LOBES_DIR)

    # Fast Path A: Pure Orthogonal Skills + Critics (0 factual books, rank<=48, rho<0.35) -> Simultaneous L2-VP Stack!
    if factual_cnt == 0 and total_rank <= 48 and max_rho < 0.35 and len(bids) <= 3:
        return (
            "skill_rank_stack",
            f"{len(bids)} orthogonal skills/critics (rank={total_rank}, rho={max_rho:.2f}) stacked simultaneously via L2-VP.",
        )

    why = (
        f"{factual_cnt} factual book(s) woken alongside other modules (V5.5 Hybrid DAG prevents SwiGLU cross-talk)"
        if factual_cnt >= 1
        else f"High-overlap or large-K modules ({len(bids)} LoRAs, rho={max_rho:.2f}) — running V5.5 Hybrid DAG"
    )
    return "multiphase_sequential", why


def _adapter_file_meta(lobe_id: str) -> dict[str, Any]:
    lobe_dir = LOBES_DIR / lobe_id
    wp = adapter_weight_path(lobe_dir / "adapters")
    fmt = "INT8" if (wp and wp.name.endswith(".int8.safetensors")) else ("FP16" if wp else "NONE")
    return {
        "format": fmt,
        "size_mb": adapter_size_mb(lobe_dir),
        "lobe_class": classify_lobe(lobe_id),
    }


def build_execution_trace(
    *,
    query: str,
    rag_mode: str,
    route_dict: dict[str, Any],
    execution_mode: str,
    mode_reason: str,
    learned_out: dict[str, Any],
    citations: list[dict[str, Any]],
    vault_ms: float = 0.0,
) -> dict[str, Any]:
    """Build a transparent, human-auditable execution trace of everything Living Mind pulled and ran."""
    active_lobes = route_dict.get("active_lobes") or []
    xray = learned_out.get("xray") or {}
    swap_info = learned_out.get("swap_info") or {}
    phases = learned_out.get("phases") or []

    adapters_pulled = []
    actual_weights = swap_info.get("active_lobes") or {}
    for a in active_lobes:
        bid = a["book_id"]
        meta = _adapter_file_meta(bid)
        eff_weight = (
            actual_weights[bid]
            if bid in actual_weights
            else (1.0 if execution_mode in ("single_full", "multiphase_sequential") else a.get("weight", 1.0))
        )
        adapters_pulled.append(
            {
                "lobe_id": bid,
                "title": a.get("title") or bid,
                "lobe_class": meta["lobe_class"],
                "format": meta["format"],
                "size_mb": meta["size_mb"],
                "weight": round(float(eff_weight), 3),
                "router_score": a.get("score"),
                "router_reasons": a.get("reasons") or [],
            }
        )

    vault_passages = [
        {
            "book_id": c.get("book_id"),
            "title": c.get("book_title") or c.get("title") or c.get("book_id"),
            "citation": c.get("citation") or "",
            "score": round(float(c.get("score", 0.0)), 3),
            "preview": str(c.get("text") or "")[:180].replace("\n", " "),
        }
        for c in (citations or [])
    ]

    total_swap_ms = round(
        sum(float(p.get("swap_ms", 0.0)) for p in phases) if phases else float(swap_info.get("swap_ms", 0.0)),
        2,
    )

    trace = {
        "trace_id": uuid.uuid4().hex[:10],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "query": query[:240],
        "rag_mode": "no_rag_pure_weights" if rag_mode == "pure_weights" else "lora_plus_vault",
        "router": {
            "route_ms": route_dict.get("route_ms", 0.0),
            "execution_mode": execution_mode,
            "mode_reason": mode_reason,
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
                for c in (route_dict.get("all_candidates") or [])[:5]
            ],
        },
        "adapters_pulled": adapters_pulled,
        "gpu_activation": {
            "swap_ms": total_swap_ms,
            "adapted_layers": xray.get("adapted_layer_count", 0),
            "total_layers": xray.get("total_layers", 0),
            "frozen_ssm_layers": xray.get("gated_deltanet_ssm_layers_frozen", 0),
            "cache_hit": bool(swap_info.get("cache_hit", False)),
        },
        "vault_reads": {
            "enabled": rag_mode != "pure_weights",
            "vault_ms": round(float(vault_ms), 2),
            "passages_read": len(vault_passages),
            "summary": (
                "0 passages read (NO RAG — answered purely from model + LoRA weights)"
                if not vault_passages
                else f"Read {len(vault_passages)} lossless vault passage(s) in {round(float(vault_ms), 1)} ms"
            ),
            "passages": vault_passages,
        },
        "phases": phases,
        "totals": {
            "elapsed_s": learned_out.get("elapsed_s", 0.0),
            "tokens": learned_out.get("tokens", 0),
            "tok_per_s": learned_out.get("tok_per_s", 0.0),
            "swap_ms": total_swap_ms,
        },
    }
    append_live_trace(trace)
    return trace


def _trace_log_path() -> Path:
    tdir = DATA_DIR / "traces"
    tdir.mkdir(parents=True, exist_ok=True)
    return tdir / "live_execution.jsonl"


def append_live_trace(trace: dict[str, Any]) -> None:
    try:
        p = _trace_log_path()
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")
    except Exception:
        pass


def read_recent_traces(limit: int = 20) -> list[dict[str, Any]]:
    p = _trace_log_path()
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]:
        if ln.strip():
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
    return list(reversed(rows))
