from __future__ import annotations

import json
import re
from pathlib import Path

from living_mind.blender_verifier import run_blender_script_verified
from living_mind.shadow_forge import call_teacher_api
from living_mind.transcript_harvester import append_verified_factory_example

OUT_DIR = Path("data_factory/gaming_aaa/deepseek_props")
EXPORTS_DIR = (OUT_DIR / "outputs").resolve()
FACTORY_JSONL = Path("data_factory/gaming_aaa/deepseek_props_verified.jsonl")

PROP_TASKS = [
    (
        "hearth_cauldron_set",
        "Build a medieval stone hearth fireplace insert with iron andirons, stacked firewood logs, glowing ember bed, hanging iron crane, and cast-iron soup cauldron (real metres, +Z up, rich bmesh bevels, 5+ Principled BSDF materials).",
    ),
    (
        "oak_trestle_table_bench",
        "Build a medieval heavy oak trestle dining table (2.0m x 0.85m x 0.76m) with mortised trestle legs, stretcher beam, pegged wedges, planked tabletop, two matching wooden benches, plus ceramic plates, wooden tankards, and a bread loaf on top.",
    ),
    (
        "rustic_box_bed",
        "Build a medieval timber box bed (2.05m x 1.25m x 1.9m) with corner posts, panelled headboard/footboard, woven slat base, straw mattress, linen pillow, folded wool blanket, and carved top rail.",
    ),
    (
        "timber_shelving_clutter",
        "Build a wall-mounted medieval oak shelf unit (1.6m wide, 3 tiers) with wooden brackets, stacked ceramic jugs, glass apothecary bottles, leather-bound books, brass candlesticks, and coiled rope.",
    ),
    (
        "iron_banded_barrels_crates",
        "Build a detailed cluster of 3 oak storage barrels (curved bmesh staves, iron hoops, bung plugs) and 2 slatted wooden shipping crates with corner cleats and scattered grain sacks.",
    ),
    (
        "wrought_iron_lantern_rack",
        "Build a hanging wrought-iron medieval wall bracket and hexagonal iron-and-amber-glass lantern with warm emission flame core, chain links, and wall-mounted iron coat/tool hooks.",
    ),
    (
        "modern_glass_office_desk",
        "Build a sleek modern minimalist architectural desk (1.8m x 0.85m x 0.75m) with brushed aluminum frame, beveled tempered glass top, ergonomic chair, ultrawide monitor with glowing screen emission, desk lamp, and stacked notebooks.",
    ),
    (
        "scifi_hologram_console",
        "Build a detailed sci-fi starship command console (2.2m wide) with angled chamfered dark-titanium housing, recessed status panels, illuminated cyan holographic projector emitter ring, control levers, and floor cable conduits.",
    ),
]

SYS_PROMPT = """You are an expert Blender 5.1 procedural 3D artist. Keep internal reasoning ultra-short (< 200 words) and output a complete, compact (~110-160 lines), deterministic, standalone Blender 5.1 Python script starting with `bpy.ops.wm.read_factory_settings(use_empty=True)`.
Requirements:
1. Use `bmesh` with bevels and rich real-scale geometry (>= 800 tris, >= 4 distinct Principled BSDF materials with realistic Base Color, Roughness, Metallic).
2. Blender 5.1 API safety: use `bsdf.inputs['Base Color']`, `bsdf.inputs['Roughness']`, `bsdf.inputs['Metallic']`, `bsdf.inputs['Emission Color']`, `bsdf.inputs['Emission Strength']`. Never use removed 3.x attributes like `use_auto_smooth`.
3. Export BOTH binary GLB (`bpy.ops.export_scene.gltf(filepath=str(OUT_DIR / f'{NAME}.glb'), export_format='GLB', export_apply=True, export_yup=True)`) AND FBX (`bpy.ops.export_scene.fbx(filepath=str(OUT_DIR / f'{NAME}.fbx'), use_selection=False, apply_unit_scale=True)`).
4. Compute exact `total_tris` across all mesh objects (`mesh.calc_loop_triangles(); len(mesh.loop_triangles)`), and print EXACTLY one telemetry line:
   `print("LM_METRIC", json.dumps({"name": NAME, "tris": total_tris, "meshes": mesh_cnt, "materials": len(bpy.data.materials), "probe_pass": total_tris >= 600}))`
Return ONLY the complete raw Python code inside ONE ```python ... ``` block."""


def main() -> None:
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if FACTORY_JSONL.exists():
        FACTORY_JSONL.unlink()

    manifest = []
    for name, desc in PROP_TASKS:
        user_p = (
            f"NAME = {name!r}\n"
            f"OUT_DIR = Path({str(EXPORTS_DIR)!r})\n"
            f"OUT_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            f"Task: {desc}"
        )
        res = call_teacher_api(
            [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": user_p}],
            max_tokens=11000,
            temperature=0.2,
        )
        raw_body = res["raw_content"] or res["text"]
        blocks = re.findall(r"```(?:python)?\s*(.*?)```", raw_body, re.DOTALL | re.IGNORECASE)
        code = max(blocks, key=len).strip() if blocks else raw_body.strip()
        sp = OUT_DIR / f"{name}.py"
        sp.write_text(code, encoding="utf-8")

        vr = run_blender_script_verified(
            sp,
            timeout_s=60,
            expected_exports=[EXPORTS_DIR / f"{name}.glb", EXPORTS_DIR / f"{name}.fbx"],
        )
        # If first attempt hit a Blender 5.1 API quirk, give DeepSeek ONE surgical self-fix turn!
        if not vr["ok"] and vr["error"]:
            fix_res = call_teacher_api(
                [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": f"```python\n{code}\n```"},
                    {"role": "user", "content": f"Blender 5.1 failed with:\n{vr['error']}\nFix the script cleanly and output the complete fixed ```python``` block."},
                ],
                max_tokens=11000,
                temperature=0.15,
            )
            m2 = re.search(r"```(?:python)?\s*(.*?)```", fix_res["raw_content"] or fix_res["text"], re.DOTALL | re.IGNORECASE)
            code2 = m2.group(1).strip() if m2 else (fix_res["raw_content"] or fix_res["text"]).strip()
            sp.write_text(code2, encoding="utf-8")
            vr = run_blender_script_verified(
                sp,
                timeout_s=60,
                expected_exports=[EXPORTS_DIR / f"{name}.glb", EXPORTS_DIR / f"{name}.fbx"],
            )
            if vr["ok"]:
                code = code2
                res["reasoning"] = (res["reasoning"] + "\n" + fix_res["reasoning"]).strip()

        print(
            f"[DeepSeek Prop] {name:<28} | ok={vr['ok']} | tris={vr['metrics'].get('tris',0)} "
            f"| mats={vr['metrics'].get('materials',0)} | {vr['elapsed_s']}s | err={vr['error'][:100]}",
            flush=True,
        )
        if vr["ok"]:
            append_verified_factory_example(
                FACTORY_JSONL,
                branch="gaming_aaa",
                task_id=name,
                teacher_id="deepseek-v4.1-flash",
                train_role="chosen_single_shot",
                prompt=desc,
                thinking=res["reasoning"],
                code_or_answer=code,
                verification=vr,
            )
        manifest.append({"name": name, "prompt": desc, "script": str(sp), "verified": vr})

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    ok_cnt = sum(1 for x in manifest if x["verified"]["ok"])
    print(f"DEEPSEEK_PROPS_DONE: {ok_cnt}/{len(manifest)} verified in Blender 5.1!", flush=True)


if __name__ == "__main__":
    main()
