from __future__ import annotations
import os

import json
import re
from pathlib import Path
from typing import Any

from living_mind.blender_verifier import run_blender_script_verified, score_blender_aaa_structure
from living_mind.brain import LivingBrain

AFTER_DIR = Path("data_qwen4/aaa_after")
AFTER_EXPORTS = AFTER_DIR / "outputs"
AFTER_EXPORTS.mkdir(parents=True, exist_ok=True)

AAA_BLENDER_SYS = (
    "You are an AAA Technical Artist & Procedural 3D Architect using Blender 5.1 Python (bpy + bmesh).\n"
    "Hard Blender 5.1 rules:\n"
    "- Start with `bpy.ops.wm.read_factory_settings(use_empty=True)`.\n"
    "- Blender 5.1 removed `ShaderNodeMixRGB` (use `ShaderNodeMix` with `data_type='RGBA'` or simple `ValToRGB`) and `BLENDER_EEVEE_NEXT` (use `BLENDER_EEVEE` or `CYCLES` CPU).\n"
    "- Use real metric dimensions, clean beveled meshes, rich PBR materials, dressed interior, numeric capsule walkability probe (`r=0.35m, h=1.8m`), binary GLB + FBX export, 3/4 PNG render, and `print('LM_METRIC', json.dumps({...}))`.\n"
    "- Keep code clean, concise (~180-230 lines), and ALWAYS finish completely with exports, render, `LM_METRIC`, and closing ``` fence."
)

AAA_CRITIC_SYS = (
    "You are a senior AAA 3D Art Director & Blender 5.1 Technical Critic. "
    "Inspect the Blender execution log, telemetry, and script. Return:\n"
    "<rubric>score breakdown</rubric>\n<issues>exact root causes & line fixes</issues>\n<verdict>SHIP or REVISE</verdict>."
)


def _extract_python(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    cleaned = re.sub(r"^\s*```(?:python)?\s*\n?", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    return cleaned.strip()


def main() -> None:
    brain = LivingBrain(os.environ.get("LIVING_MIND_MODEL", str(Path.home() / "splash-models" / "unbound-mlx-4bit")))
    tests = [
        (
            "after_trapper_cabin",
            "Two-Storey Lakeside Trapper's Timber Cabin (UNSEEN — Base Qwen4 scored 15/100)",
            f"Write a complete, deterministic, standalone Blender 5.1 Python script (Last Light AAA workflow) to build an enterable Two-Storey Lakeside Trapper's Timber Cabin (7.2m x 5.6m) with coursed bevelled fieldstone plinth (0.45m), stone fireplace/chimney, half-timbered walls (oak posts, studs, braces, wall plates), jettied loft with joists & floorboards, steep pitched shingled roof with rafters, mullioned leaded windows with shutters, front door with threshold, open-tread loft staircase, richly dressed interior (hearth embers & cauldron, oak trestle table & benches, box bed, shelving with lantern, barrels/crates, warm point light), numeric --probe capsule walkability (r=0.35m, h=1.8m) & stair headroom (>=1.8m) check, binary GLB ({AFTER_EXPORTS}/after_trapper_cabin.glb), FBX ({AFTER_EXPORTS}/after_trapper_cabin.fbx), EEVEE exterior 3/4 PNG ({AFTER_EXPORTS}/after_trapper_ext.png, 768x512), and print LM_METRIC JSON.",
            [AFTER_EXPORTS / "after_trapper_cabin.glb", AFTER_EXPORTS / "after_trapper_cabin.fbx", AFTER_EXPORTS / "after_trapper_ext.png"],
        ),
        (
            "after_modern_rooftop_studio",
            "Modern Minimalist Rooftop Glass Studio Loft (UNSEEN Cross-Style Transfer)",
            f"Write a complete, deterministic, standalone Blender 5.1 Python script to build an enterable Modern Minimalist Rooftop Glass Studio Loft (8.0m x 6.0m) with dark steel frame columns, floor-to-ceiling tinted glass curtain walls, cantilevered timber deck with glass railing, architectural concrete floor, warm recessed ceiling LED cove light, dressed modern interior (low-profile sofa, glass coffee table, cantilevered desk with monitor & lamp, minimalist bookshelf), numeric capsule doorway walkability probe (r=0.35m, h=1.8m), binary GLB ({AFTER_EXPORTS}/after_modern_studio.glb), FBX ({AFTER_EXPORTS}/after_modern_studio.fbx), EEVEE 3/4 PNG render ({AFTER_EXPORTS}/after_modern_studio.png, 768x512), and print LM_METRIC JSON.",
            [AFTER_EXPORTS / "after_modern_studio.glb", AFTER_EXPORTS / "after_modern_studio.fbx", AFTER_EXPORTS / "after_modern_studio.png"],
        ),
    ]

    results: dict[str, Any] = {}
    for tid, title, prompt, exports in tests:
        for exp in exports:
            exp.unlink(missing_ok=True)
        print(f"\n=== AFTER EVAL (5600-TOK TWO-HAT): {title} ===", flush=True)
        out = brain.generate_text(
            messages=[{"role": "system", "content": AAA_BLENDER_SYS}, {"role": "user", "content": prompt}],
            lobe_weights={"aaa_structures_blender": 1.0},
            max_tokens=7200,
            temp=0.2,
            enable_thinking=False,
            strip_thinking=False,
        )
        code = _extract_python(out["text"])
        sp = AFTER_DIR / f"{tid}.py"
        sp.write_text(code, encoding="utf-8")
        vr = run_blender_script_verified(sp, timeout_s=90, expected_exports=exports)
        sc = score_blender_aaa_structure(code, vr)
        print(
            f"  [Draft 1] ({out.get('tokens', '?')} toks @ {out.get('tok_per_s', '?')} tok/s) score={sc['score']}/100 | "
            f"blender_ok={vr['blender_ok']} | tris={sc['tris']} | mats={sc['materials']} | probe={sc['probe_pass']} | "
            f"glb={sc['glb_ok']} | fbx={sc['fbx_ok']} | png={sc['png_ok']} | err={sc['error'][:160]}",
            flush=True,
        )

        # Up to 2 Two-Hat 9ms Critic + Blender Oracle surgical revision rounds!
        for rev_idx in range(1, 3):
            if sc["score"] >= 88 and vr["ok"]:
                break
            c_user = (
                f"TASK: {title}\nTELEMETRY: {json.dumps(vr, default=str)[:900]}\n"
                f"SCRIPT:\n```python\n{code[:2400]}\n```\nReturn <rubric>, <issues>, and <verdict>."
            )
            crit = brain.generate_text(
                messages=[{"role": "system", "content": AAA_CRITIC_SYS}, {"role": "user", "content": c_user}],
                lobe_weights={"aaa_critic": 1.0},
                max_tokens=260,
                temp=0.05,
            )
            print(f"  [9ms Critic R{rev_idx} ({crit['swap_info']['swap_ms']} ms)]: {crit['text'].strip()[:200]}", flush=True)
            fix_p = (
                f"{prompt}\n\nPrevious draft scored {sc['score']}/100.\n"
                f"Exact Blender 5.1 Error:\n{vr['error'][:600]}\n"
                f"Critic Feedback:\n{crit['text'][:500]}\n"
                f"Previous Script (fix ALL bugs cleanly and keep concise so it completes 100%):\n```python\n{code[:8000]}\n```\n"
                f"Output ONE complete, bug-free Blender 5.1 ```python``` script."
            )
            out2 = brain.generate_text(
                messages=[{"role": "system", "content": AAA_BLENDER_SYS}, {"role": "user", "content": fix_p}],
                lobe_weights={"aaa_structures_blender": 1.0},
                max_tokens=7200,
                temp=0.15,
                enable_thinking=False,
                strip_thinking=False,
            )
            code2 = _extract_python(out2["text"])
            sp2 = AFTER_DIR / f"{tid}_rev{rev_idx}.py"
            sp2.write_text(code2, encoding="utf-8")
            vr2 = run_blender_script_verified(sp2, timeout_s=90, expected_exports=exports)
            sc2 = score_blender_aaa_structure(code2, vr2)
            accepted = (sc2["score"] > sc["score"]) or (vr2["ok"] and not vr["ok"])
            print(
                f"  [Surgical Rev {rev_idx}] ({out2.get('tokens', '?')} toks) score={sc['score']} -> {sc2['score']}/100 | "
                f"accepted={accepted} | blender_ok={vr2['blender_ok']} | tris={sc2['tris']} | mats={sc2['materials']} | "
                f"probe={sc2['probe_pass']} | glb={sc2['glb_ok']} | fbx={sc2['fbx_ok']} | png={sc2['png_ok']} | err={sc2['error'][:160]}",
                flush=True,
            )
            if accepted:
                sc, vr, code = sc2, vr2, code2
                sp.write_text(code2, encoding="utf-8")

        results[tid] = {"score": sc, "run": vr}

    summary = json.loads((AFTER_DIR / "summary.json").read_text()) if (AFTER_DIR / "summary.json").exists() else {}
    summary.update(
        {
            "after_trapper_cabin_score": results["after_trapper_cabin"]["score"]["score"],
            "after_trapper_cabin_tris": results["after_trapper_cabin"]["score"]["tris"],
            "after_trapper_cabin_materials": results["after_trapper_cabin"]["score"]["materials"],
            "after_trapper_cabin_probe": results["after_trapper_cabin"]["score"]["probe_pass"],
            "after_trapper_cabin_ok": results["after_trapper_cabin"]["run"]["ok"],
            "after_modern_studio_score": results["after_modern_rooftop_studio"]["score"]["score"],
            "after_modern_studio_tris": results["after_modern_rooftop_studio"]["score"]["tris"],
            "after_modern_studio_materials": results["after_modern_rooftop_studio"]["score"]["materials"],
            "after_modern_studio_probe": results["after_modern_rooftop_studio"]["score"]["probe_pass"],
            "after_modern_studio_ok": results["after_modern_rooftop_studio"]["run"]["ok"],
        }
    )
    (AFTER_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== QWEN4 GAMING AAA FINAL SUMMARY ===\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
