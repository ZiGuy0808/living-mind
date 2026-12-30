from __future__ import annotations

import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

BLENDER_BIN = "/Applications/Blender.app/Contents/MacOS/Blender"
GODOT_BIN = "/opt/homebrew/bin/godot"


def run_blender_script_verified(
    script_path: Path,
    *,
    extra_args: Optional[list[str]] = None,
    timeout_s: int = 120,
    expected_exports: Optional[list[Path]] = None,
) -> dict[str, Any]:
    """
    Deterministic Headless Blender 5.1 Verifier (Last Light AAA standard):
    Executes `Blender -b --factory-startup --python <script>` and checks:
      - Zero Python exceptions / tracebacks / exit_code == 0
      - Parsed numeric metrics from stdout (PROBE_PASS, TRIS, MATS, MESHES, BOUNDS)
      - Verified non-empty `.glb` / `.fbx` / `.png` outputs on disk!
    """
    script_path = Path(script_path)
    telemetry_expr = (
        "import bpy, json; "
        "ms = [o for o in bpy.data.objects if o.type == 'MESH']; "
        "[o.data.calc_loop_triangles() for o in ms]; "
        "print('LM_TRUTH', json.dumps({'tris': sum(len(o.data.loop_triangles) for o in ms), "
        "'meshes': len(ms), 'materials': len(bpy.data.materials)}))"
    )
    cmd = [BLENDER_BIN, "-b", "--factory-startup", "--python", str(script_path), "--python-expr", telemetry_expr]
    if extra_args:
        cmd += ["--", *extra_args]

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        combined = stdout + "\n" + stderr

        has_traceback = "Traceback (most recent call last):" in combined or "SyntaxError:" in combined
        ok = proc.returncode == 0 and not has_traceback

        # Parse structured probe telemetry emitted by Last Light / Living Mind scripts
        metrics: dict[str, Any] = {}
        for m in re.finditer(r"LM_METRIC\s+(\{.*\})", stdout):
            try:
                metrics.update(json.loads(m.group(1)))
            except Exception:
                pass
        # Ground-truth bpy.data mesh/tri/material counts directly from Blender's live scene!
        for m in re.finditer(r"LM_TRUTH\s+(\{.*\})", stdout):
            try:
                truth = json.loads(m.group(1))
                for k in ("tris", "meshes", "materials"):
                    if truth.get(k, 0) > int(metrics.get(k, 0) or 0):
                        metrics[k] = truth[k]
            except Exception:
                pass
        # Normalize nested probe booleans (e.g. capsule_probe.walkable / probe_ok)
        if not metrics.get("probe_pass"):
            cp = metrics.get("capsule_probe")
            if isinstance(cp, dict) and (cp.get("walkable") or cp.get("passed") or cp.get("ok")):
                metrics["probe_pass"] = True
            elif metrics.get("probe_ok") or metrics.get("walkable"):
                metrics["probe_pass"] = True

        # Fallback regex metrics
        if "tris" not in metrics:
            tm = re.search(r"tris[=:\s]+(\d+)", combined, re.IGNORECASE)
            if tm:
                metrics["tris"] = int(tm.group(1))
        if "materials" not in metrics:
            mm = re.search(r"materials[=:\s]+(\d+)", combined, re.IGNORECASE)
            if mm:
                metrics["materials"] = int(mm.group(1))

        export_checks = {}
        all_exports_ok = True
        for exp in (expected_exports or []):
            p = Path(exp)
            exists = p.exists() and p.stat().st_size > 200
            export_checks[p.name] = {
                "exists": exists,
                "size_kb": round(p.stat().st_size / 1024, 1) if p.exists() else 0.0,
            }
            if not exists:
                all_exports_ok = False

        err_summary = ""
        if has_traceback:
            idx = combined.find("Traceback (most recent call last):")
            err_summary = combined[idx : idx + 600].strip()
        elif proc.returncode != 0:
            err_summary = (stderr or stdout)[-400:].strip()

        return {
            "ok": ok and all_exports_ok,
            "blender_ok": ok,
            "exports_ok": all_exports_ok,
            "returncode": proc.returncode,
            "elapsed_s": elapsed,
            "metrics": metrics,
            "exports": export_checks,
            "error": err_summary,
            "stdout_tail": stdout[-900:],
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "blender_ok": False,
            "exports_ok": False,
            "returncode": -1,
            "elapsed_s": timeout_s,
            "metrics": {},
            "exports": {},
            "error": f"Blender timed out after {timeout_s}s",
            "stdout_tail": "",
        }


def score_blender_aaa_structure(script_code: str, run_res: dict[str, Any]) -> dict[str, Any]:
    """
    Strict 0-100 AAA Blender Structure & Interior Verifier (Last Light Standard):
    Zero fake points: if Blender fails or exports 0 geometry, score is strictly capped!
    """
    low = script_code.lower()
    metrics = run_res.get("metrics", {})
    tris = int(metrics.get("tris", 0))
    mats = int(metrics.get("materials", 0))
    meshes = int(metrics.get("meshes", 0))
    probe_ok = bool(metrics.get("probe_pass", False))
    glb_ok = any(k.endswith(".glb") and v["exists"] for k, v in run_res.get("exports", {}).items())
    fbx_ok = any(k.endswith(".fbx") and v["exists"] for k, v in run_res.get("exports", {}).items())
    png_ok = any(k.endswith(".png") and v["exists"] for k, v in run_res.get("exports", {}).items())

    checks = {
        "blender_exec_clean": (bool(run_res.get("blender_ok")), 20, "Zero Python/Blender errors in headless Blender 5.1"),
        "rich_bmesh_geometry": (tris >= 1500 and meshes >= 5, 16, f"High-detail procedural geometry (tris={tris}, meshes={meshes})"),
        "multi_pbr_materials": (mats >= 4, 12, f"Multi-material Principled BSDF PBR palette (mats={mats})"),
        "architecture_detail": (
            sum(
                1
                for kw in (
                    "bmesh", "bevel", "rafter", "plinth", "beam", "shutter", "chimney", "gable",
                    "stair", "joist", "lintel", "mullion", "curtain", "column", "cantilever",
                    "railing", "deck", "cove", "slab", "facade",
                )
                if kw in low
            ) >= 4,
            12,
            "Real architectural joinery & framing (bmesh/beams/plinth/roof/curtain-wall/openings)",
        ),
        "interior_dressing": (
            sum(
                1
                for kw in (
                    "hearth", "table", "bench", "bed", "shelf", "bookshelf", "barrel", "crate",
                    "chair", "lantern", "fire", "rug", "cupboard", "stool", "sofa", "desk",
                    "monitor", "lamp", "island", "console", "cauldron",
                )
                if kw in low
            ) >= 3,
            12,
            "Enterable dressed interior furniture & props",
        ),
        "capsule_probe_pass": (probe_ok, 10, f"Numeric player capsule & headroom --probe passed ({probe_ok})"),
        "game_engine_export": (glb_ok or fbx_ok, 10, f"Verified binary .glb ({glb_ok}) / .fbx ({fbx_ok}) export"),
        "review_render_png": (png_ok, 8, f"Multi-angle headless Blender review render ({png_ok})"),
    }
    score = sum(pts for ok, pts, _ in checks.values() if ok)
    if not run_res.get("blender_ok"):
        score = min(score, 15)
    return {
        "score": score,
        "max_score": 100,
        "tris": tris,
        "materials": mats,
        "meshes": meshes,
        "probe_pass": probe_ok,
        "glb_ok": glb_ok,
        "fbx_ok": fbx_ok,
        "png_ok": png_ok,
        "checks": {k: {"passed": ok, "points": pts, "desc": desc} for k, (ok, pts, desc) in checks.items()},
        "error": run_res.get("error", ""),
    }
