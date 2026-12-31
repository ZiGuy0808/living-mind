from __future__ import annotations
import os

import json
import re
from pathlib import Path

from living_mind.blender_verifier import run_blender_script_verified, score_blender_aaa_structure
from living_mind.brain import LivingBrain

AFTER_DIR = Path("data_qwen4/aaa_after")
OUT_DIR = AFTER_DIR / "outputs"


def _extract_error_line(err: str) -> int | None:
    ms = re.findall(r"line\s+(\d+)", err)
    return int(ms[-1]) if ms else None


def main() -> None:
    # 1) Ground-truth re-score of Qwen4's zero-shot Modern Rooftop Glass Studio Loft!
    mod_path = AFTER_DIR / "after_modern_rooftop_studio.py"
    mod_exports = [OUT_DIR / "after_modern_studio.glb", OUT_DIR / "after_modern_studio.fbx", OUT_DIR / "after_modern_studio.png"]
    vr_mod = run_blender_script_verified(mod_path, timeout_s=90, expected_exports=mod_exports)
    sc_mod = score_blender_aaa_structure(mod_path.read_text(encoding="utf-8"), vr_mod)
    print(f"[Modern Rooftop Studio Ground-Truth] score={sc_mod['score']}/100 | tris={sc_mod['tris']} | meshes={sc_mod['meshes']} | mats={sc_mod['materials']} | probe={sc_mod['probe_pass']} | glb={sc_mod['glb_ok']} | fbx={sc_mod['fbx_ok']} | png={sc_mod['png_ok']}", flush=True)

    # 2) Qwen4 Surgical Line-Patch Loop on its own 6,193-token Trapper's Timber Cabin Draft 1!
    cab_path = AFTER_DIR / "after_trapper_cabin.py"
    cab_exports = [OUT_DIR / "after_trapper_cabin.glb", OUT_DIR / "after_trapper_cabin.fbx", OUT_DIR / "after_trapper_ext.png"]
    code = cab_path.read_text(encoding="utf-8")
    vr_cab = run_blender_script_verified(cab_path, timeout_s=90, expected_exports=cab_exports)
    sc_cab = score_blender_aaa_structure(code, vr_cab)
    print(f"[Trapper Cabin Start] score={sc_cab['score']}/100 | blender_ok={vr_cab['blender_ok']} | err={vr_cab['error'][:180]}", flush=True)

    brain = LivingBrain(os.environ.get("LIVING_MIND_MODEL", str(Path.home() / "splash-models" / "unbound-mlx-4bit")))
    for step in range(1, 7):
        if vr_cab["blender_ok"] and sc_cab["score"] >= 85:
            break
        lines = code.splitlines()
        err_line = _extract_error_line(vr_cab["error"]) or len(lines)
        lo = max(0, err_line - 15)
        hi = min(len(lines), err_line + 15)
        helper_defs = "\n".join(f"L{i+1}: {l}" for i, l in enumerate(lines[:140]) if l.startswith("def ") or l.startswith("    ") and i > 0 and lines[i-1].startswith("def "))
        window = "\n".join(f"L{i+1}: {lines[i]}" for i in range(lo, hi))
        patch_prompt = (
            "You are Qwen4 Surgical Blender 5.1 Debugger.\n"
            f"Blender 5.1 Traceback:\n{vr_cab['error'][:500]}\n\n"
            f"Helper signatures in this file:\n{helper_defs[:1200]}\n\n"
            f"Code around line {err_line}:\n{window}\n\n"
            "Return ONLY a JSON object with keys `old` (exact verbatim lines to replace from the window, without L##: prefixes) "
            "and `new` (the fixed Python lines with exact indentation). No markdown prose."
        )
        out = brain.generate_text(
            messages=[
                {"role": "system", "content": "Return strictly valid JSON {\"old\": \"...\", \"new\": \"...\"} to fix the exact Blender 5.1 Python error."},
                {"role": "user", "content": patch_prompt},
            ],
            lobe_weights={"aaa_structures_blender": 1.0},
            max_tokens=360,
            temp=0.05,
        )
        raw = out["text"].strip()
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            print(f"  [Patch {step}] Non-JSON response: {raw[:140]}", flush=True)
            continue
        try:
            patch = json.loads(m.group(0))
            old_s, new_s = str(patch["old"]), str(patch["new"])
        except Exception as e:
            print(f"  [Patch {step}] JSON parse error: {e} | {raw[:140]}", flush=True)
            continue
        if old_s and old_s in code:
            cand_code = code.replace(old_s, new_s, 1)
            cab_path.write_text(cand_code, encoding="utf-8")
            vr_new = run_blender_script_verified(cab_path, timeout_s=90, expected_exports=cab_exports)
            sc_new = score_blender_aaa_structure(cand_code, vr_new)
            print(f"  [Patch {step}] APPLIED ({out['tok_per_s']} tok/s) -> score={sc_new['score']}/100 | blender_ok={vr_new['blender_ok']} | tris={sc_new['tris']} | mats={sc_new['materials']} | probe={sc_new['probe_pass']} | glb={sc_new['glb_ok']} | png={sc_new['png_ok']} | err={vr_new['error'][:140]}", flush=True)
            code, vr_cab, sc_cab = cand_code, vr_new, sc_new
        else:
            print(f"  [Patch {step}] old_s not found verbatim: {old_s[:100]!r}", flush=True)

    summary = json.loads((AFTER_DIR / "summary.json").read_text()) if (AFTER_DIR / "summary.json").exists() else {}
    summary.update(
        {
            "after_trapper_cabin_score": sc_cab["score"],
            "after_trapper_cabin_tris": sc_cab["tris"],
            "after_trapper_cabin_meshes": sc_cab["meshes"],
            "after_trapper_cabin_materials": sc_cab["materials"],
            "after_trapper_cabin_probe": sc_cab["probe_pass"],
            "after_trapper_cabin_ok": vr_cab["ok"],
            "after_modern_studio_score": sc_mod["score"],
            "after_modern_studio_tris": sc_mod["tris"],
            "after_modern_studio_meshes": sc_mod["meshes"],
            "after_modern_studio_materials": sc_mod["materials"],
            "after_modern_studio_probe": sc_mod["probe_pass"],
            "after_modern_studio_ok": vr_mod["ok"],
        }
    )
    (AFTER_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== UPDATED QWEN4 GAMING AAA SUMMARY ===\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
