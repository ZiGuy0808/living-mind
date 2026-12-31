#!/usr/bin/env python3
"""
Living Mind V4 — Simultaneous Multi-LoRA Stacking Benchmark (NO RAG, 0 Tools)

Tests whether waking TWO isolated LoRAs simultaneously via Gram Variance-Preserving
Exact Rank-Stack Synapse Mixing beats Frozen Base and Single-LoRA baselines on
genuinely cross-domain tasks requiring BOTH modules in the same answer:

  Track 1 (6 Qs): Cross-Book Multi-Hop Synthesis (Aethelgard + KJV Historical)
  Track 2 (6 Qs): Physics + Executable Python (academic_physics + coding_python_algorithms)
  Track 3 (6 Qs): Quantitative Economics + Calculus (economics_star + academic_math_v2)

Run:
  PYTHONPATH=. LIVING_MIND_DATA=./data_qwen4 LIVING_MIND_MODEL=/path/to/qwen4 \
    .venv/bin/python benchmarks/bench_multi_lora_stack.py
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

from living_mind.brain import LivingBrain
from living_mind.config import DATA_DIR
from living_mind.factory_trainer import run_pytest_on_solution

# ─── Track 1: Cross-Book Multi-Hop Synthesis (Aethelgard + KJV Historical) ──
TRACK1_ITEMS = [
    {
        "id": "cb1",
        "prompt": (
            "Answer both parts concisely in one paragraph (no lookup): "
            "(1) In The Chronicles of Aethelgard, what exact frequency in Hz is the Prism Key tuned to? "
            "(2) In 2 Kings 18:4 (KJV), which king broke the brazen serpent and what name did he call it?"
        ),
        "must_a": ["528"],
        "must_b": ["hezekiah", "nehushtan"],
    },
    {
        "id": "cb2",
        "prompt": (
            "Answer both parts concisely: "
            "(1) In The Chronicles of Aethelgard, what is the punishment for counterfeiting a Lucent? "
            "(2) In Judges 3:31 (KJV), who slew 600 Philistines and what weapon did he use?"
        ),
        "must_a": ["exile", "mistlands"],
        "must_b": ["shamgar", "ox goad"],
    },
    {
        "id": "cb3",
        "prompt": (
            "Answer both parts concisely: "
            "(1) In The Chronicles of Aethelgard, who tuned the Prism Key? "
            "(2) In 2 Kings 5 (KJV), how many times did Elisha tell Naaman to dip himself in the Jordan River to be healed of leprosy?"
        ),
        "must_a": ["lyra", "thorne"],
        "must_b": ["seven", "7"],
    },
    {
        "id": "cb4",
        "prompt": (
            "Answer both parts concisely: "
            "(1) In The Chronicles of Aethelgard, what is the name of the Seventh Vent where the Null Core rests? "
            "(2) In 1 Samuel 17 (KJV), how many smooth stones did David pick out of the brook before facing Goliath?"
        ),
        "must_a": ["whispering well"],
        "must_b": ["five", "5"],
    },
    {
        "id": "cb5",
        "prompt": (
            "Answer both parts concisely: "
            "(1) In The Chronicles of Aethelgard, what is the currency called (the coin whose counterfeiting leads to exile)? "
            "(2) In 2 Kings 2 (KJV), which prophet asked Elijah for a double portion of his spirit before Elijah was taken up in a whirlwind?"
        ),
        "must_a": ["lucent"],
        "must_b": ["elisha"],
    },
    {
        "id": "cb6",
        "prompt": (
            "Answer both parts concisely: "
            "(1) In The Chronicles of Aethelgard, what is the name of the forbidden region people are exiled to? "
            "(2) In Judges 7 (KJV), how many men remained in Gideon's army after the water-lapping test?"
        ),
        "must_a": ["mistlands"],
        "must_b": ["300", "three hundred"],
    },
]

# ─── Track 2: Physics + Executable Python (pytest verified) ─────────────────
TRACK2_ITEMS = [
    {
        "id": "pp1",
        "prompt": (
            "Write a Python function `lorentz_time_dilation(dt_proper: float, v_frac_c: float) -> float` "
            "that returns the dilated time interval `dt = gamma * dt_proper` in special relativity, "
            "where `v_frac_c = v / c`. Raise `ValueError` if `abs(v_frac_c) >= 1.0` or `dt_proper < 0`. "
            "Return only a Python code block."
        ),
        "test": (
            "import math, pytest\n"
            "def test_lorentz():\n"
            "    assert math.isclose(lorentz_time_dilation(10.0, 0.6), 12.5, rel_tol=1e-6)\n"
            "    assert math.isclose(lorentz_time_dilation(4.0, 0.0), 4.0, rel_tol=1e-6)\n"
            "    assert math.isclose(lorentz_time_dilation(1.0, -0.8), 1.0 / 0.6, rel_tol=1e-6)\n"
            "    with pytest.raises(ValueError):\n"
            "        lorentz_time_dilation(1.0, 1.0)\n"
            "    with pytest.raises(ValueError):\n"
            "        lorentz_time_dilation(-2.0, 0.5)\n"
        ),
    },
    {
        "id": "pp2",
        "prompt": (
            "Write a Python function `relativistic_doppler(f0: float, beta: float) -> float` "
            "that computes the observed frequency for a source approaching an observer at speed `v = beta * c` "
            "(positive `beta` means approaching, so frequency increases: `f0 * sqrt((1 + beta) / (1 - beta))`). "
            "Raise `ValueError` if `abs(beta) >= 1.0` or `f0 <= 0`. Return only a Python code block."
        ),
        "test": (
            "import math, pytest\n"
            "def test_doppler():\n"
            "    assert math.isclose(relativistic_doppler(100.0, 0.6), 200.0, rel_tol=1e-6)\n"
            "    assert math.isclose(relativistic_doppler(100.0, -0.6), 50.0, rel_tol=1e-6)\n"
            "    assert math.isclose(relativistic_doppler(500.0, 0.0), 500.0, rel_tol=1e-6)\n"
            "    with pytest.raises(ValueError):\n"
            "        relativistic_doppler(100.0, 1.0)\n"
        ),
    },
    {
        "id": "pp3",
        "prompt": (
            "Write a Python function `thin_lens_image(f: float, do: float) -> float` using the thin lens equation "
            "`1/f = 1/do + 1/di` to return image distance `di`. Raise `ValueError` if `do == f` (image at infinity) "
            "or `f == 0` or `do == 0`. Return only a Python code block."
        ),
        "test": (
            "import math, pytest\n"
            "def test_lens():\n"
            "    assert math.isclose(thin_lens_image(10.0, 20.0), 20.0, rel_tol=1e-6)\n"
            "    assert math.isclose(thin_lens_image(10.0, 5.0), -10.0, rel_tol=1e-6)\n"
            "    with pytest.raises(ValueError):\n"
            "        thin_lens_image(10.0, 10.0)\n"
        ),
    },
    {
        "id": "pp4",
        "prompt": (
            "Write a Python function `lc_resonance_hz(L: float, C: float) -> float` that computes the resonant "
            "frequency in Hertz `1 / (2 * pi * sqrt(L * C))` of an LC circuit. "
            "Raise `ValueError` if `L <= 0` or `C <= 0`. Return only a Python code block."
        ),
        "test": (
            "import math, pytest\n"
            "def test_lc():\n"
            "    assert math.isclose(lc_resonance_hz(1.0 / (2*math.pi), 1.0 / (2*math.pi)), 1.0, rel_tol=1e-6)\n"
            "    assert math.isclose(lc_resonance_hz(0.25, 1.0 / (math.pi**2)), 1.0, rel_tol=1e-6)\n"
            "    with pytest.raises(ValueError):\n"
            "        lc_resonance_hz(0.0, 1e-6)\n"
        ),
    },
    {
        "id": "pp5",
        "prompt": (
            "Write a Python function `projectile_range(v0: float, angle_deg: float, g: float = 9.81) -> float` "
            "that computes the horizontal range `v0^2 * sin(2 * theta) / g` on level ground. "
            "Raise `ValueError` if `v0 < 0` or `g <= 0` or `angle_deg < 0` or `angle_deg > 90`. "
            "Return only a Python code block."
        ),
        "test": (
            "import math, pytest\n"
            "def test_proj():\n"
            "    assert math.isclose(projectile_range(10.0, 45.0, 10.0), 10.0, rel_tol=1e-6)\n"
            "    assert math.isclose(projectile_range(20.0, 30.0, 10.0), 40.0 * math.sin(math.radians(60.0)), rel_tol=1e-6)\n"
            "    assert math.isclose(projectile_range(10.0, 0.0, 10.0), 0.0, abs_tol=1e-9)\n"
            "    with pytest.raises(ValueError):\n"
            "        projectile_range(-5.0, 45.0)\n"
        ),
    },
    {
        "id": "pp6",
        "prompt": (
            "Write a Python function `escape_velocity(mass_kg: float, radius_m: float) -> float` "
            "using `G = 6.67430e-11` to return `sqrt(2 * G * M / R)`. "
            "Raise `ValueError` if `mass_kg <= 0` or `radius_m <= 0`. Return only a Python code block."
        ),
        "test": (
            "import math, pytest\n"
            "def test_esc():\n"
            "    v_earth = escape_velocity(5.9722e24, 6.371e6)\n"
            "    assert 11100.0 < v_earth < 11250.0\n"
            "    with pytest.raises(ValueError):\n"
            "        escape_velocity(0.0, 6.371e6)\n"
        ),
    },
]

# ─── Track 3: Quantitative Economics + Hard Math (Exact numeric boxed) ──────
TRACK3_ITEMS = [
    {
        "id": "em1",
        "prompt": (
            "A monopolist faces inverse demand P(Q) = 100 - 2Q and total cost C(Q) = 20Q + 50. "
            "Find the profit-maximizing price P*. Give your final numeric answer as Final Answer: \\boxed{...}."
        ),
        "answer": 60.0,
    },
    {
        "id": "em2",
        "prompt": (
            "Two symmetric Cournot duopolists face inverse demand P = 120 - Q (where Q = q1 + q2) "
            "and each has constant marginal cost c = 30. Find the total market output Q* in Nash equilibrium. "
            "Give your final numeric answer as Final Answer: \\boxed{...}."
        ),
        "answer": 60.0,
    },
    {
        "id": "em3",
        "prompt": (
            "A competitive market has inverse demand P = 80 - Q and inverse supply P = 20 + Q. "
            "A per-unit tax of t = 12 is imposed. Calculate the deadweight loss (DWL) created by the tax. "
            "Give your final numeric answer as Final Answer: \\boxed{...}."
        ),
        "answer": 36.0,
    },
    {
        "id": "em4",
        "prompt": (
            "A monopolist has constant marginal cost MC = 15 and faces constant price elasticity of demand e = -2.5. "
            "Using the Lerner index, compute the profit-maximizing price P*. "
            "Give your final numeric answer as Final Answer: \\boxed{...}."
        ),
        "answer": 25.0,
    },
    {
        "id": "em5",
        "prompt": (
            "A consumer has utility U(x, y) = x^0.4 * y^0.6 with income I = 200, price px = 4, and price py = 6. "
            "Find the utility-maximizing quantity of good x (x*). "
            "Give your final numeric answer as Final Answer: \\boxed{...}."
        ),
        "answer": 20.0,
    },
    {
        "id": "em6",
        "prompt": (
            "A firm has production function Q(K, L) = K^0.5 * L^0.5 with rental rate r = 9 and wage w = 4. "
            "What is the minimum total cost required to produce Q = 30 units of output? "
            "Give your final numeric answer as Final Answer: \\boxed{...}."
        ),
        "answer": 360.0,
    },
]


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def _extract_number(text: str) -> float | None:
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        nums = re.findall(r"-?\d+(?:\.\d+)?", boxed[-1].replace(",", ""))
        if nums:
            return float(nums[-1])
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(nums[-1]) if nums else None


def _grade_track1(text: str, item: dict[str, Any]) -> tuple[bool, bool, bool]:
    low = text.lower()
    ok_a = any(k in low for k in item["must_a"])
    ok_b = any(k in low for k in item["must_b"])
    return (ok_a and ok_b), ok_a, ok_b


def main() -> None:
    brain = LivingBrain()
    brain.ensure_loaded()

    report: dict[str, Any] = {"tracks": {}}

    tracks = [
        ("cross_book_synthesis", "the_chronicles_of_aethelgard", "kjv_02_historical", TRACK1_ITEMS, "t1"),
        ("physics_plus_python", "academic_physics", "coding_python_algorithms", TRACK2_ITEMS, "t2"),
        ("economics_plus_math", "economics_star", "academic_math_v2", TRACK3_ITEMS, "t3"),
    ]

    for tname, lobe_a, lobe_b, items, kind in tracks:
        print(f"\n==================== {tname} ({lobe_a} + {lobe_b}) ====================", flush=True)
        configs = [
            ("base", {}),
            (f"only_{lobe_a}", {lobe_a: 1.0}),
            (f"only_{lobe_b}", {lobe_b: 1.0}),
            ("stack_2lora", {lobe_a: 0.5, lobe_b: 0.5}),
        ]
        t_res: dict[str, Any] = {}
        for cname, weights in configs:
            t0 = time.perf_counter()
            passed = 0
            swap_ms_list = []
            for it in items:
                use_think = (kind == "t3")
                out = brain.generate_text(
                    [{"role": "user", "content": it["prompt"]}],
                    lobe_weights=weights,
                    max_tokens=512 if kind in ("t2", "t3") else 220,
                    temp=0.0,
                    enable_thinking=use_think,
                    max_think_tokens=320 if use_think else None,
                )
                txt = out.get("text", "")
                swap_ms_list.append(float((out.get("swap_info") or {}).get("swap_ms", 0.0)))
                if kind == "t1":
                    ok, _, _ = _grade_track1(txt, it)
                elif kind == "t2":
                    code = _extract_code(txt)
                    ok, _ = run_pytest_on_solution(code, it["test"], timeout_s=4.0)
                else:
                    val = _extract_number(txt)
                    ok = val is not None and abs(val - it["answer"]) <= 0.05
                if ok:
                    passed += 1
            elapsed = round(time.perf_counter() - t0, 1)
            pct = round(100.0 * passed / len(items), 1)
            avg_swap = round(sum(swap_ms_list) / max(len(swap_ms_list), 1), 1)
            t_res[cname] = {"passed": passed, "total": len(items), "pct": pct, "elapsed_s": elapsed, "avg_swap_ms": avg_swap}
            print(f"  {cname:32s} | {passed}/{len(items)} ({pct:5.1f}%) | {elapsed:5.1f}s | swap={avg_swap}ms", flush=True)
        report["tracks"][tname] = t_res

    brain.reset_to_base()

    # Aggregate summary across all 18 cross-domain problems
    agg = {}
    for key_idx, label in [(0, "base"), (1, "single_a"), (2, "single_b"), (3, "stack_2lora")]:
        p_sum = 0
        n_sum = 0
        t_sum = 0.0
        for tname, t_res in report["tracks"].items():
            cname = list(t_res.keys())[key_idx]
            p_sum += t_res[cname]["passed"]
            n_sum += t_res[cname]["total"]
            t_sum += t_res[cname]["elapsed_s"]
        agg[label] = {"passed": p_sum, "total": n_sum, "pct": round(100.0 * p_sum / n_sum, 1), "elapsed_s": round(t_sum, 1)}

    report["overall"] = agg
    out_file = DATA_DIR / "multi_lora_stack_benchmark.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== OVERALL CROSS-DOMAIN 2-LORA STACKING SUMMARY (18 Qs, NO RAG) ===")
    for k, v in agg.items():
        print(f"  {k:14s}: {v['passed']}/{v['total']} ({v['pct']}%) in {v['elapsed_s']}s")
    print(f"Saved report -> {out_file}")


if __name__ == "__main__":
    main()
