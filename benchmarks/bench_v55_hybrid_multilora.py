#!/usr/bin/env python3
"""
Living Mind V5.5 — Unified Simultaneous + Sequential Hybrid Multi-LoRA Benchmark (NO RAG, 0 Tools)

Empirically verifies ALL multi-LoRA composition regimes on Qwen 4 35B-A3B (MLX 4-bit):
  Suite A (6 unseen cross-book Qs, Aethelgard + KJV):
    1. Old Diluted 0.5 / 0.5 Simultaneous (cubic SwiGLU alpha^3 collapse)
    2. New Unscaled ~1.0 / ~1.0 Simultaneous (exact rank-stack, isolates SwiGLU Hadamard cross-talk)
    3. V5.5 Hybrid Sequential 1.0 (zero-dilution isolated book phases + synthesis)

  Suite B (6 executable Physics + Python problems — 3 LoRAs SIMULTANEOUSLY!):
    - `academic_physics` + `coding_python_algorithms` + `critic_concise_reasoning`
    - Stacked simultaneously via V5.5 Orthogonality-Preserving Gain (~0.95 each, 1 swap, 1 pass!)
    - Verified via live `pytest` execution!

  Suite C (4 Free-Form 3-to-4 LoRA Multi-Hop Prompts — ZERO `(1)/(2)` regex!):
    - Natural prose combining 3 or 4 LoRAs (Aethelgard + KJV + Physics + Python / Economics + Math)
    - Tests Tier-2 Free-Form DAG Micro-Planner + upstream `depends_on` handoff + simultaneous skill stacks!
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from living_mind.brain import LivingBrain
from living_mind.config import DATA_DIR
from living_mind.factory_trainer import run_pytest_on_solution
from benchmarks.bench_multi_lora_stack import TRACK1_ITEMS, TRACK2_ITEMS, _extract_code, _grade_track1

FREEFORM_4LORA_ITEMS = [
    {
        "id": "ff1_4lora_bridge",
        "lobes": [
            {"book_id": "the_chronicles_of_aethelgard", "title": "The Chronicles of Aethelgard"},
            {"book_id": "kjv_02_historical", "title": "KJV Historical Books"},
            {"book_id": "academic_physics", "title": "Academic Physics"},
            {"book_id": "coding_python_algorithms", "title": "Python Algorithms & Coding"},
        ],
        "prompt": (
            "Write a short answer covering three things in one reply: first, explain who tuned the Prism Key in "
            "The Chronicles of Aethelgard and what exact frequency in Hz it uses; second, mention what name King Hezekiah "
            "gave the brazen serpent he broke in 2 Kings 18:4 (KJV); third, write a Python function "
            "`prism_wavelength_m(freq_hz: float = 528.0, speed_mps: float = 343.0) -> float` that computes acoustic "
            "wavelength `speed_mps / freq_hz` (raising `ValueError` if `freq_hz <= 0`), and include it in a ```python``` block."
        ),
        "must_text": [["lyra", "thorne"], ["528"], ["hezekiah", "nehushtan"]],
        "pytest_code": (
            "import math, pytest\n"
            "def test_wl():\n"
            "    assert math.isclose(prism_wavelength_m(528.0, 343.0), 343.0 / 528.0, rel_tol=1e-5)\n"
            "    assert math.isclose(prism_wavelength_m(100.0, 300.0), 3.0, rel_tol=1e-6)\n"
            "    with pytest.raises(ValueError):\n"
            "        prism_wavelength_m(0.0)\n"
        ),
    },
    {
        "id": "ff2_4lora_econ_books",
        "lobes": [
            {"book_id": "the_chronicles_of_aethelgard", "title": "The Chronicles of Aethelgard"},
            {"book_id": "kjv_02_historical", "title": "KJV Historical Books"},
            {"book_id": "economics_star", "title": "Economics (Micro & Macro)"},
            {"book_id": "academic_math_v2", "title": "Academic Math & Calculus"},
        ],
        "prompt": (
            "In one unified response, answer all three: what is Aethelgard's currency called and what is the punishment "
            "for counterfeiting it in The Chronicles of Aethelgard? Also, how many men remained in Gideon's army after "
            "the water-lapping test in Judges 7 (KJV)? Finally, if a monopolist has inverse demand P(Q) = 100 - 2Q and "
            "total cost C(Q) = 20Q + 50, what is the profit-maximizing price P*?"
        ),
        "must_text": [["lucent"], ["exile", "mistlands"], ["300", "three hundred"], ["60"]],
        "pytest_code": None,
    },
    {
        "id": "ff3_3lora_books_code",
        "lobes": [
            {"book_id": "the_chronicles_of_aethelgard", "title": "The Chronicles of Aethelgard"},
            {"book_id": "kjv_02_historical", "title": "KJV Historical Books"},
            {"book_id": "coding_python_algorithms", "title": "Python Algorithms & Coding"},
        ],
        "prompt": (
            "Combine these three items concisely: state the name of the Seventh Vent where the Null Core rests in "
            "The Chronicles of Aethelgard, state how many smooth stones David picked from the brook in 1 Samuel 17 (KJV), "
            "and write a Python function `shards_from_lucents(lucents: int) -> int` returning `lucents * 12` (raising "
            "`ValueError` if `lucents < 0`) in a ```python``` block."
        ),
        "must_text": [["whispering well"], ["five", "5"]],
        "pytest_code": (
            "import pytest\n"
            "def test_shards():\n"
            "    assert shards_from_lucents(3) == 36\n"
            "    assert shards_from_lucents(0) == 0\n"
            "    with pytest.raises(ValueError):\n"
            "        shards_from_lucents(-1)\n"
        ),
    },
    {
        "id": "ff4_3lora_physics_python_book",
        "lobes": [
            {"book_id": "the_chronicles_of_aethelgard", "title": "The Chronicles of Aethelgard"},
            {"book_id": "academic_physics", "title": "Academic Physics"},
            {"book_id": "coding_python_algorithms", "title": "Python Algorithms & Coding"},
        ],
        "prompt": (
            "Tell me which extinct precursor civilization built the Null Core in The Chronicles of Aethelgard and what "
            "forbidden region counterfeiters are exiled to, and then write a Python function "
            "`lc_resonance_hz(L: float, C: float) -> float` computing `1 / (2 * pi * sqrt(L * C))` "
            "(raising `ValueError` if `L <= 0` or `C <= 0`) inside a ```python``` block."
        ),
        "must_text": [["vaelorian"], ["mistlands"]],
        "pytest_code": (
            "import math, pytest\n"
            "def test_lc():\n"
            "    assert math.isclose(lc_resonance_hz(0.25, 1.0 / (math.pi ** 2)), 1.0, rel_tol=1e-6)\n"
            "    with pytest.raises(ValueError):\n"
            "        lc_resonance_hz(0.0, 1e-6)\n"
        ),
    },
]


def main() -> None:
    brain = LivingBrain()
    brain.ensure_loaded()
    report: dict[str, Any] = {}

    # ─── Suite A: 2 Factual Books Ablation (0.5/0.5 vs Unscaled 1.0/1.0 vs V5.5 Sequential 1.0) ──
    print("\n================ SUITE A: 2 FACTUAL BOOKS ABLATION (Aethelgard + KJV, NO RAG) ================", flush=True)
    suite_a: dict[str, Any] = {}
    for label, mode in [
        ("simultaneous_diluted_0.5", "diluted"),
        ("simultaneous_unscaled_1.0", "unscaled"),
        ("v55_hybrid_sequential_1.0", "hybrid"),
    ]:
        t0 = time.perf_counter()
        passed, a_ok, b_ok = 0, 0, 0
        swaps = []
        for it in TRACK1_ITEMS:
            if mode == "diluted":
                out = brain.generate_text(
                    [{"role": "user", "content": it["prompt"]}],
                    lobe_weights={"the_chronicles_of_aethelgard": 0.5, "kjv_02_historical": 0.5},
                    max_tokens=220, temp=0.0, enable_thinking=False, skip_normalize=True,
                )
            elif mode == "unscaled":
                out = brain.generate_text(
                    [{"role": "user", "content": it["prompt"]}],
                    lobe_weights={"the_chronicles_of_aethelgard": 1.0, "kjv_02_historical": 1.0},
                    max_tokens=220, temp=0.0, enable_thinking=False, skip_normalize=True,
                )
            else:
                out = brain.generate_hybrid(
                    it["prompt"],
                    [
                        {"book_id": "the_chronicles_of_aethelgard", "title": "The Chronicles of Aethelgard"},
                        {"book_id": "kjv_02_historical", "title": "KJV Historical Books"},
                    ],
                    max_tokens=220, brief_tokens=110, temp=0.0,
                )
            ok, oa, ob = _grade_track1(out.get("text", ""), it)
            if ok: passed += 1
            if oa: a_ok += 1
            if ob: b_ok += 1
            swaps.append(float((out.get("swap_info") or {}).get("swap_ms", 0.0)))
        dt = round(time.perf_counter() - t0, 1)
        avg_sw = round(sum(swaps) / max(len(swaps), 1), 1)
        suite_a[label] = {
            "passed": passed, "total": len(TRACK1_ITEMS), "pct": round(100.0 * passed / len(TRACK1_ITEMS), 1),
            "aethelgard_passed": a_ok, "kjv_passed": b_ok, "elapsed_s": dt, "avg_swap_ms": avg_sw,
        }
        print(f"  {label:28s} | {passed}/6 ({suite_a[label]['pct']:5.1f}%) [A={a_ok}/6, KJV={b_ok}/6] | {dt:5.1f}s | swap={avg_sw}ms", flush=True)
    report["suite_a_factual_books"] = suite_a

    # ─── Suite B: 3-LoRA SIMULTANEOUS Unscaled Stack (Physics + Python + Concise Critic, 1 pass!) ──
    print("\n================ SUITE B: 3-LORA SIMULTANEOUS UNSCALED STACK (Physics + Python + Critic) ================", flush=True)
    lobes_3skill = [
        {"book_id": "academic_physics", "title": "Academic Physics"},
        {"book_id": "coding_python_algorithms", "title": "Python Algorithms & Coding"},
        {"book_id": "critic_concise_reasoning", "title": "Concise Reasoning Critic"},
    ]
    t0 = time.perf_counter()
    p3, sw3, modes3 = 0, [], []
    for it in TRACK2_ITEMS:
        out = brain.generate_hybrid(it["prompt"], lobes_3skill, max_tokens=512, temp=0.0)
        modes3.append(out.get("dispatch_mode", "unknown"))
        sw3.append(float((out.get("swap_info") or {}).get("swap_ms", 0.0)))
        code = _extract_code(out.get("text", ""))
        ok, _ = run_pytest_on_solution(code, it["test"], timeout_s=4.0)
        if ok: p3 += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {it['id']} | mode={out.get('dispatch_mode')} | swap={sw3[-1]:.1f}ms | {out.get('elapsed_s')}s", flush=True)
    dt3 = round(time.perf_counter() - t0, 1)
    report["suite_b_3lora_simultaneous"] = {
        "passed": p3, "total": len(TRACK2_ITEMS), "pct": round(100.0 * p3 / len(TRACK2_ITEMS), 1),
        "dispatch_modes": list(set(modes3)), "avg_swap_ms": round(sum(sw3) / max(len(sw3), 1), 1), "elapsed_s": dt3,
    }
    print(f"  3-LoRA Simultaneous Unscaled Stack : {p3}/6 ({report['suite_b_3lora_simultaneous']['pct']}%) in {dt3}s | avg_swap={report['suite_b_3lora_simultaneous']['avg_swap_ms']}ms", flush=True)

    # ─── Suite C: Free-Form 3-to-4 LoRA Hybrid DAG (ZERO `(1)/(2)` regex!) ──
    print("\n================ SUITE C: FREE-FORM 3-TO-4 LORA HYBRID DAG (ZERO REGEX, NO RAG) ================", flush=True)
    t0 = time.perf_counter()
    p4 = 0
    c_details = []
    for it in FREEFORM_4LORA_ITEMS:
        out = brain.generate_hybrid(it["prompt"], it["lobes"], max_tokens=520, brief_tokens=150, temp=0.0)
        txt = out.get("text", "")
        low = txt.lower()
        text_ok = all(any(k in low for k in grp) for grp in it["must_text"])
        code_ok = True
        if it["pytest_code"]:
            code_ok, _ = run_pytest_on_solution(_extract_code(txt), it["pytest_code"], timeout_s=4.0)
        ok = text_ok and code_ok
        if ok: p4 += 1
        ph_summary = [p.get("phase") for p in (out.get("phases") or [])]
        print(f"  [{'PASS' if ok else 'FAIL'}] {it['id']} (text={text_ok}, pytest={code_ok}) | phases={len(ph_summary)} | swap={out['swap_info']['swap_ms']}ms", flush=True)
        for p in ph_summary:
            print(f"       -> {p}", flush=True)
        c_details.append({"id": it["id"], "passed": ok, "text_ok": text_ok, "code_ok": code_ok, "phases": ph_summary, "swap_ms": out["swap_info"]["swap_ms"]})
    dt4 = round(time.perf_counter() - t0, 1)
    report["suite_c_freeform_3_to_4_lora_dag"] = {
        "passed": p4, "total": len(FREEFORM_4LORA_ITEMS), "pct": round(100.0 * p4 / len(FREEFORM_4LORA_ITEMS), 1),
        "elapsed_s": dt4, "items": c_details,
    }
    print(f"  Free-Form 3-to-4 LoRA Hybrid DAG   : {p4}/{len(FREEFORM_4LORA_ITEMS)} ({report['suite_c_freeform_3_to_4_lora_dag']['pct']}%) in {dt4}s", flush=True)

    brain.reset_to_base()
    out_file = DATA_DIR / "v55_hybrid_multilora_benchmark.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full V5.5 Multi-LoRA benchmark -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
