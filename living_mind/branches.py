from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .cartridge_codec import adapter_size_mb, adapter_weight_path, has_sealed_adapter
from .config import BASE_DIR, LOBES_DIR

DATA_FACTORY_DIR = BASE_DIR / "data_factory"

# First-class Cognitive Branches in Living Mind V3
BRANCH_REGISTRY: dict[str, dict[str, Any]] = {
    "gaming_aaa": {
        "title": "Gaming & AAA 3D Engineering",
        "subtitle": "Blender 5.1 procedural structures/cabins/interiors, human biomechanics & IK, physics, Mantaflow FX, Godot 4.7",
        "git_branch": "branch/gaming-aaa",
        "lobes": [
            "aaa_structures_blender",
            "aaa_human_anim_physics",
            "aaa_fx_godot",
            "game_craft_deepseek",
            "aaa_critic",
        ],
        "factory_dir": str(DATA_FACTORY_DIR / "gaming_aaa"),
        "verifiers": ["Blender 5.1 headless --probe + tri/mat + Cycles/EEVEE renders", "Godot 4.7 --headless", "93-frame Play+Restart + Chromium"],
    },
    "critical_thinking": {
        "title": "Critical Thinking, Strategy & Verification",
        "subtitle": "Multi-book Chess Mastery + Stockfish CPU Blunder-Only RLVR (Thinking ON) + 9ms Chess Critic + Neuro-Symbolic Math/Logic",
        "git_branch": "branch/critical-thinking",
        "lobes": [
            "chess_books",
            "chess_tactics",
            "chess_critic",
        ],
        "factory_dir": str(DATA_FACTORY_DIR / "chess"),
        "verifiers": ["Stockfish CPU Lichess Win% delta", "python-chess legality", "Neuro-Symbolic Python sandbox"],
    },
    "academic_college": {
        "title": "College Academic STEM Mastery (4 Isolated Subject Cartridges)",
        "subtitle": "Separate University Physics, Hard Math (MATH-500), Chemistry & Biology cartridges trained on OpenStax + Worked Derivations (0% Benchmaxxing)",
        "git_branch": "branch/academic-college",
        "lobes": [
            "academic_physics",
            "academic_math",
            "academic_chemistry",
            "academic_biology",
        ],
        "factory_dir": str(DATA_FACTORY_DIR / "academic"),
        "verifiers": ["MMLU-Pro Physics/Chemistry/Biology (10-opt)", "MATH-500 L3-L5 SymPy Exact Equivalence", "13-gram Zero-Contamination Audit"],
    },
    "knowledge_engineering": {
        "title": "Knowledge, Memory & Cross-Branch Synthesis",
        "subtitle": "100% Lossless Zstd Vault + HippoRAG 2 PPR Multi-Hop Graph + Temporal Edges + KnOTS SVD + Zero-Click Sleep Daemon",
        "git_branch": "branch/knowledge-engineering",
        "lobes": [
            "the_chronicles_of_aethelgard",
            "last_light_architecture_bible",
            "kjv_01_pentateuch",
            "kjv_02_historical",
            "kjv_03_wisdom",
            "kjv_04_prophets",
            "kjv_05_gospels",
            "kjv_06_epistles_rev",
            "kjv_master_avg_r32",
            "valdris_vol1",
            "valdris_vol2",
            "valdris_vol3",
            "valdris_vol4",
            "valdris_vol5",
            "valdris_vol6",
        ],
        "factory_dir": str(DATA_FACTORY_DIR / "knowledge"),
        "verifiers": ["Lossless SHA/char verification", "Closed-Book 0% RAG Exam", "HippoRAG 2 PPR multi-hop chains"],
    },
}


def get_branch_overview(lobes_dir: Path = LOBES_DIR) -> list[dict[str, Any]]:
    """Return live status of every cognitive branch, its sealed lobes, and reusable factory counts."""
    out = []
    for bid, meta in BRANCH_REGISTRY.items():
        lobe_statuses = []
        for lid in meta["lobes"]:
            sfile = adapter_weight_path(lobes_dir / lid / "adapters")
            cfile = lobes_dir / lid / "adapters" / "adapter_config.json"
            if sfile is not None and sfile.exists():
                cfg = json.loads(cfile.read_text()) if cfile.exists() else {}
                lobe_statuses.append(
                    {
                        "lobe_id": lid,
                        "sealed": True,
                        "size_mb": round(sfile.stat().st_size / (1024 * 1024), 2),
                        "rank": cfg.get("lora_parameters", {}).get("rank"),
                        "method": cfg.get("training_method", "disc_seal_rlvr"),
                    }
                )
            else:
                lobe_statuses.append({"lobe_id": lid, "sealed": False, "size_mb": 0.0})

        fdir = Path(meta["factory_dir"])
        factory_files = sorted(p.name for p in fdir.rglob("*") if p.is_file()) if fdir.exists() else []
        out.append(
            {
                "branch_id": bid,
                **meta,
                "lobe_statuses": lobe_statuses,
                "factory_file_count": len(factory_files),
                "factory_files_preview": factory_files[:12],
            }
        )
    return out
