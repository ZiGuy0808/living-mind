#!/usr/bin/env python3
"""
Living Mind V5.5 — Zero-GPU Cross-Domain Router Precision & False-Wake Stress Test

Verifies across ALL 43+ sealed LoRAs (0.0 GB GPU, <3s CPU):
  1. All 24 real multi-language coding/debugging prompts (Python, JS, C++20, Bash):
     -> ZERO false wakes of Blender 3D (`aaa_*`), Economics (`economics_*`), Chess (`chess_*`),
        Standalone Critics (`critic_*`), or Factual Books (`the_chronicles_of_aethelgard`, `kjv_*`, `valdris_*`)!
  2. 10 real domain + casual queries:
     -> Authentic domain queries STILL wake their exact target LoRA cleanly (100% recall),
        while casual chat ("hi", weekend brainstorming) wakes 0 LoRAs (0% OOD false positives)!
"""
from __future__ import annotations

import json
import sys
from typing import Any

from benchmarks.bench_agentic_engineering import TASKS, build_task_prompt
from living_mind.execution_trace import choose_execution_mode
from living_mind.router import GuardedLobeRouter
from living_mind.vault import ExactVault

FORBIDDEN_ON_CODING = (
    "aaa_critic",
    "aaa_structures",
    "blender",
    "economics_",
    "chess_",
    "kjv_",
    "valdris_",
    "the_chronicles_of_aethelgard",
)

DOMAIN_PROBES: list[dict[str, Any]] = [
    {
        "id": "dom_blender",
        "q": "Write a Blender 5.1 bpy script to build a gothic cathedral with bevel modifiers and emission shaders.",
        "expect_any": ["aaa_structures_blender"],
        "forbid": ["economics_star", "kjv_"],
    },
    {
        "id": "dom_economics",
        "q": "A monopolist faces inverse demand P(Q) = 100 - 2Q and marginal cost MC = 20. Find profit-maximizing price P*.",
        "expect_any": ["economics_star"],
        "forbid": ["aaa_critic", "aaa_structures_blender", "kjv_"],
    },
    {
        "id": "dom_physics",
        "q": "In special relativity, calculate the Lorentz factor gamma and time dilation when v = 0.6c.",
        "expect_any": ["academic_physics"],
        "forbid": ["aaa_critic", "economics_star", "kjv_"],
    },
    {
        "id": "dom_aethelgard",
        "q": "In The Chronicles of Aethelgard, what exact frequency in Hz is the Prism Key tuned to?",
        "expect_any": ["the_chronicles_of_aethelgard"],
        "forbid": ["valdris_", "aaa_critic", "economics_star"],
    },
    {
        "id": "dom_kjv",
        "q": "In 2 Kings 18:4 (KJV), which king broke the brazen serpent and what name did he call it?",
        "expect_any": ["kjv_02_historical", "kjv_master_all66"],
        "forbid": ["aaa_critic", "economics_star"],
    },
    {
        "id": "dom_crossbook",
        "q": "(1) In The Chronicles of Aethelgard, who tuned the Prism Key? (2) In 2 Kings 18:4 (KJV), what did King Hezekiah call the brazen serpent?",
        "expect_any": ["the_chronicles_of_aethelgard"],
        "expect_exec_mode": "multiphase_sequential",
        "forbid": ["aaa_critic", "economics_star"],
    },
    {
        "id": "dom_python",
        "q": "Write a Python pytest-verified algorithm for Dijkstra shortest path using heapq.",
        "expect_any": ["coding_python_algorithms"],
        "forbid": ["aaa_critic", "aaa_structures_blender", "economics_star"],
    },
    {
        "id": "dom_chess",
        "q": "Analyze this chess FEN position and find the best move to avoid a checkmate blunder.",
        "expect_any": ["chess_tactics", "chess_critic", "chess_books"],
        "forbid": ["aaa_critic", "economics_star"],
    },
    {
        "id": "casual_hi",
        "q": "hi",
        "expect_empty": True,
    },
    {
        "id": "casual_weekend",
        "q": "can you help me brainstorm 3 fun weekend ideas",
        "expect_empty": True,
    },
]


def main() -> None:
    vault = ExactVault()
    router = GuardedLobeRouter(vault)
    print(f"=== ROUTER PRECISION AUDIT ACROSS {len(router.available_trained_lobes())} SEALED LORAS (0.0 GB GPU) ===")

    # Part 1: All 24 real coding/debugging prompts
    coding_false_wakes: list[tuple[str, list[str]]] = []
    coding_activations: dict[str, int] = {}
    for t in TASKS:
        dec = router.route(build_task_prompt(t), max_active=3)
        woken = [a["book_id"] for a in dec.active_lobes]
        for bid in woken:
            coding_activations[bid] = coding_activations.get(bid, 0) + 1
        bad = [bid for bid in woken if any(bid.startswith(p) or p in bid for p in FORBIDDEN_ON_CODING)]
        if bad:
            coding_false_wakes.append((t["id"], bad))

    print(f"\n[Part 1] 24 Real Multi-Language Coding Tasks:")
    print(f"  Activations   : {coding_activations}")
    print(f"  False wakes   : {len(coding_false_wakes)}/24 -> {coding_false_wakes}")

    # Part 2: 10 Authentic Domain + Casual Probes
    print(f"\n[Part 2] 10 Domain & Casual Probes:")
    dom_passed = 0
    for p in DOMAIN_PROBES:
        dec = router.route(p["q"], max_active=3)
        woken = [a["book_id"] for a in dec.active_lobes]
        em, _ = choose_execution_mode(dec.active_lobes)
        ok = True
        if p.get("expect_empty"):
            ok = len(woken) == 0
        else:
            if p.get("expect_any") and not any(w in p["expect_any"] for w in woken):
                ok = False
            if p.get("forbid") and any(any(w.startswith(f) or f in w for f in p["forbid"]) for w in woken):
                ok = False
            if p.get("expect_exec_mode") and em != p["expect_exec_mode"]:
                ok = False
        if ok:
            dom_passed += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {p['id']:16s} | mode={em:21s} | woken={woken} ({dec.route_ms}ms)")

    all_ok = (len(coding_false_wakes) == 0) and (dom_passed == len(DOMAIN_PROBES))
    print(f"\nVERDICT: coding_false_wakes={len(coding_false_wakes)}/24 | domain_probes={dom_passed}/{len(DOMAIN_PROBES)} | {'ALL PASS' if all_ok else 'NEEDS TUNING'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
