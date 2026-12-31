from __future__ import annotations
import os

import json
import re
import time
from pathlib import Path

from living_mind.blender_verifier import run_blender_script_verified, score_blender_aaa_structure
from living_mind.brain import LivingBrain
from living_mind.chess_arena import CHESS_FACTORY_DIR, ChessArena

OUT_DIR = Path("data_qwen4/diagnostics")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BLENDER_OUT = (OUT_DIR / "before_blender_outputs").resolve()
BLENDER_OUT.mkdir(parents=True, exist_ok=True)

UNSEEN_CABIN_PROMPT = f"""Write a complete, deterministic, standalone Blender 5.1 Python script (Last Light AAA workflow) to build an enterable **Two-Storey Lakeside Trapper's Timber Cabin** (7.2m x 5.6m) with:
- Coursed bevelled fieldstone plinth (0.45m) and stone fireplace/chimney on the gable wall
- Half-timbered walls (real oak posts, studs, Mann diagonal braces, timber wall plates) and jettied upper loft storey with floor joists and staggered floorboards
- Steep pitched shingled roof with rafters, purlins, ridge beam, and gable bargeboards
- Mullioned leaded-glass windows with hinged wooden shutters, front timber door with threshold
- Open-tread interior staircase leading to the loft
- Richly dressed interior: stone hearth with glowing embers & cauldron, heavy oak trestle table with benches, rustic box bed with pillow/blanket, wall shelving with ceramic jugs/lantern, storage barrels/crates, and warm interior point light
- Numeric `--probe` walkability & headroom check verifying a player capsule (r=0.35m, h=1.8m) clears the front doorway and stairs have >= 1.8m headroom
- Export BOTH binary GLB (`{BLENDER_OUT}/before_trapper_cabin.glb`) AND FBX (`{BLENDER_OUT}/before_trapper_cabin.fbx`) AND render an exterior 3/4 PNG (`{BLENDER_OUT}/before_trapper_ext.png`, 768x512, fast EEVEE or 16-sample Cycles)
- Print exact telemetry: `print("LM_METRIC", json.dumps({{"name": "trapper_cabin", "tris": total_tris, "meshes": mesh_cnt, "materials": len(bpy.data.materials), "probe_pass": probe_pass}}))`
Return ONLY a single ```python ... ``` block."""


def main() -> None:
    brain = LivingBrain(os.environ.get("LIVING_MIND_MODEL", str(Path.home() / "splash-models" / "unbound-mlx-4bit")))

    # 1) Base Qwen4-35B-A3B Diagnostic on Unseen AAA Blender Cabin
    print("=== DIAGNOSTIC 1: BASE QWEN4-35B ON UNSEEN AAA BLENDER CABIN ===", flush=True)
    out = brain.generate_text(
        messages=[
            {"role": "system", "content": "You are an expert Blender 5.1 procedural 3D architect. Output one clean, bug-free ```python``` script."},
            {"role": "user", "content": UNSEEN_CABIN_PROMPT},
        ],
        lobe_weights={},
        max_tokens=4200,
        temp=0.2,
        enable_thinking=False,
        strip_thinking=False,
    )
    m = re.search(r"```(?:python)?\s*(.*?)```", out["text"], re.DOTALL | re.IGNORECASE)
    code = m.group(1).strip() if m else out["text"].strip()
    sp = OUT_DIR / "before_trapper_cabin.py"
    sp.write_text(code, encoding="utf-8")
    vr = run_blender_script_verified(
        sp,
        timeout_s=90,
        expected_exports=[
            BLENDER_OUT / "before_trapper_cabin.glb",
            BLENDER_OUT / "before_trapper_cabin.fbx",
            BLENDER_OUT / "before_trapper_ext.png",
        ],
    )
    sc = score_blender_aaa_structure(code, vr)
    (OUT_DIR / "before_cabin_report.json").write_text(json.dumps({"score": sc, "run": vr, "tok_s": out["tok_per_s"]}, indent=2))
    print(f"[BEFORE Cabin] score={sc['score']}/100 | blender_ok={vr['blender_ok']} | tris={sc['tris']} | mats={sc['materials']} | probe={sc['probe_pass']} | glb={sc['glb_ok']} | fbx={sc['fbx_ok']} | png={sc['png_ok']} | err={sc['error'][:160]}", flush=True)

    # 2) Base Qwen4-35B-A3B Diagnostic on Chess (Thinking ON!): 24 Held-Out Puzzles + 30 Train Blunder Harvest + 4 Stockfish CPU Games!
    print("\n=== DIAGNOSTIC 2: BASE QWEN4-35B CHESS (THINKING ON + STOCKFISH 19) ===", flush=True)
    arena = ChessArena(brain)
    eval_puzzles = json.loads((CHESS_FACTORY_DIR / "puzzles_eval_heldout.json").read_text())
    train_puzzles = json.loads((CHESS_FACTORY_DIR / "puzzles_train.json").read_text())
    # Stratified 24 held-out eval slice (8 easy + 8 med + 8 hard) for fast, zero-variance comparison!
    eval_24 = eval_puzzles[0:8] + eval_puzzles[20:28] + eval_puzzles[40:48]
    (CHESS_FACTORY_DIR / "puzzles_eval_24.json").write_text(json.dumps(eval_24, indent=2))

    pz_before = arena.evaluate_puzzles(eval_24, lobe_weights={}, enable_thinking=True)
    print(f"[BEFORE Chess Held-Out 24] {json.dumps(pz_before)}", flush=True)

    # Surprise-Gated Harvest on 36 training puzzles (ONLY saves misses/blunders + clean APPROVE for Critic!)
    pz_harvest = arena.evaluate_puzzles(
        train_puzzles[:36],
        lobe_weights={},
        enable_thinking=True,
        harvest_blunders_to=CHESS_FACTORY_DIR / "qwen4_blunders_harvested.jsonl",
    )
    print(f"[HARVEST Chess Train 36]   {json.dumps(pz_harvest)}", flush=True)

    sf_before = arena.play_stockfish_match(
        num_games=4,
        max_plies=36,
        stockfish_nodes=800,
        lobe_weights={},
        enable_thinking=True,
    )
    print(f"[BEFORE Stockfish 4 Games] {json.dumps(sf_before)}", flush=True)

    summary = {
        "before_cabin_score": sc["score"],
        "before_cabin_tris": sc["tris"],
        "before_cabin_ok": vr["ok"],
        "before_chess_puzzles": pz_before,
        "harvest_chess_train": pz_harvest,
        "before_stockfish_match": sf_before,
    }
    (OUT_DIR / "qwen4_stage0_summary.json").write_text(json.dumps(summary, indent=2))
    print("STAGE0_DIAGNOSTIC_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
