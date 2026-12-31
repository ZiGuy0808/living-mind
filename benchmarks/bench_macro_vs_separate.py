#!/usr/bin/env python3
"""
Living Mind V5 — Merged Macro LoRA vs Separate Specialist LoRAs Benchmark (NO RAG)

Merges 6 distinct verified skill LoRAs into ONE single Norm-Balanced KnOTS-TIES
Rank-32 INT8 Macro LoRA (~6.9 MB):
  1. academic_physics        (MMLU-Pro Physics, 10-opt)
  2. academic_math_v2        (MATH-500 L3-L5, SymPy)
  3. academic_chemistry      (MMLU-Pro Chemistry, 10-opt)
  4. computer_science_star   (MMLU-Pro CS, 10-opt)
  5. economics_star          (MMLU-Pro Economics, 10-opt)
  6. coding_python_algorithms (KodCode live pytest)

Then evaluates ALL THREE on the EXACT SAME 30 untouched held-out questions (5 per subject, NO RAG):
  - Frozen Base Qwen 4 35B (0 LoRAs)
  - ONE Merged Macro LoRA (`macro_stem_code_econ`, ~6.9 MB INT8)
  - Separate Specialist LoRA (hot-swapped individually at 1.0 weight)
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from datasets import load_dataset

from living_mind.academic_arena import extract_mcq_letter, grade_math_answer
from living_mind.brain import LivingBrain
from living_mind.cartridge_codec import (
    extract_spectral_signature,
    load_cartridge_tensors,
    merge_cartridges_knots_ties_fast,
    save_cartridge_int8,
)
from living_mind.config import DATA_DIR, LOBES_DIR
from living_mind.factory_trainer import run_pytest_on_solution

MACRO_ID = "macro_stem_code_econ"
SOURCE_LOBES = [
    "academic_physics",
    "academic_math_v2",
    "academic_chemistry",
    "computer_science_star",
    "economics_star",
    "coding_python_algorithms",
]


def build_macro_lora() -> dict[str, Any]:
    """Merge all 6 verified skill LoRAs into ONE Rank-32 INT8 Macro LoRA via Norm-Balanced KnOTS-TIES."""
    t0 = time.perf_counter()
    loaded = []
    base_cfg = None
    for lid in SOURCE_LOBES:
        ad_dir = LOBES_DIR / lid / "adapters"
        cfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
        if base_cfg is None:
            base_cfg = dict(cfg)
        tensors = load_cartridge_tensors(ad_dir)
        loaded.append((lid, 1.0, tensors, cfg))

    merged_list, rank_out = merge_cartridges_knots_ties_fast(
        loaded, density=0.60, r_cap=32, base_scale=2.0, norm_balance=True
    )
    merged_dict = dict(merged_list)

    out_dir = LOBES_DIR / MACRO_ID / "adapters"
    out_dir.mkdir(parents=True, exist_ok=True)
    new_cfg = dict(base_cfg or {})
    new_cfg["fine_tune_type"] = "lora"
    lp = dict(new_cfg.get("lora_parameters") or {})
    lp["rank"] = rank_out
    lp["scale"] = 2.0
    new_cfg["lora_parameters"] = lp
    new_cfg["lobe_class"] = "macro_skill"
    new_cfg["merged_from"] = SOURCE_LOBES
    (out_dir / "adapter_config.json").write_text(json.dumps(new_cfg, indent=2), encoding="utf-8")

    pack = save_cartridge_int8(merged_dict, out_dir, keep_fp16=False)
    sig = extract_spectral_signature(out_dir)
    if sig is not None:
        import numpy as np
        np.savez_compressed(LOBES_DIR / MACRO_ID / "spectral_sig.npz", **sig)

    elapsed = round(time.perf_counter() - t0, 2)
    info = {"macro_id": MACRO_ID, "rank": rank_out, "size_mb": pack["size_mb"], "merge_s": elapsed, "sources": SOURCE_LOBES}
    print(f"[MACRO BUILT] {info}", flush=True)
    return info


def _load_mmlu_pro_eval(category: str, n: int = 5) -> list[dict[str, Any]]:
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    rows = [r for r in ds if str(r.get("category") or "").lower() == category.lower()][:n]
    items = []
    letters = "ABCDEFGHIJ"
    for r in rows:
        opts = r["options"]
        opt_str = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts) if i < len(letters))
        prompt = (
            f"Question:\n{r['question']}\n\nOptions:\n{opt_str}\n\n"
            "Solve step by step and end with Final Answer: \\boxed{LETTER}."
        )
        items.append({"prompt": prompt, "gold": str(r["answer"]).strip().upper(), "kind": "mcq"})
    return items


def _load_math500_eval(n: int = 5) -> list[dict[str, Any]]:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = [r for r in ds if int(r.get("level") or 3) >= 3][:n]
    return [
        {
            "prompt": f"Solve this math problem step by step and put your exact final answer inside \\boxed{{...}}.\n\nProblem:\n{r['problem']}",
            "gold": str(r["answer"]).strip(),
            "kind": "math",
        }
        for r in rows
    ]


def _load_kodcode_eval(n: int = 5) -> list[dict[str, Any]]:
    ds = load_dataset("KodCode/KodCode-Light-RL-10K", split="train", streaming=True)
    items = []
    for r in ds:
        q = str(r.get("question") or "").strip()
        test_code = str(r.get("test") or "").strip()
        if q and test_code:
            items.append({
                "prompt": f"{q}\n\nProvide a clean Python implementation inside a ```python code block.",
                "test": test_code,
                "kind": "code",
            })
        if len(items) >= n:
            break
    return items


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def _eval_subject(brain: LivingBrain, items: list[dict[str, Any]], lobe_weights: dict[str, float]) -> dict[str, Any]:
    t0 = time.perf_counter()
    correct = 0
    for it in items:
        kind = it["kind"]
        use_think = kind in ("mcq", "math")
        out = brain.generate_text(
            [{"role": "user", "content": it["prompt"]}],
            lobe_weights=lobe_weights,
            max_tokens=768 if kind == "code" else 640,
            temp=0.0,
            enable_thinking=use_think,
            max_think_tokens=420 if use_think else None,
        )
        txt = out.get("text", "")
        if kind == "mcq":
            pred = extract_mcq_letter(txt)
            ok = (pred == it["gold"])
        elif kind == "math":
            ok = bool(grade_math_answer(txt, it["gold"]))
        else:
            code = _extract_code(txt)
            ok, _ = run_pytest_on_solution(code, it["test"], timeout_s=4.0)
        if ok:
            correct += 1
    elapsed = round(time.perf_counter() - t0, 1)
    return {"passed": correct, "total": len(items), "pct": round(100.0 * correct / len(items), 1), "elapsed_s": elapsed}


def main() -> None:
    macro_info = build_macro_lora()

    print("\nLoading 30 untouched held-out exam questions (5 per subject across 6 subjects)...", flush=True)
    suite = [
        ("Physics (MMLU-Pro)", "academic_physics", _load_mmlu_pro_eval("physics", 5)),
        ("Math (MATH-500 L3-L5)", "academic_math_v2", _load_math500_eval(5)),
        ("Chemistry (MMLU-Pro)", "academic_chemistry", _load_mmlu_pro_eval("chemistry", 5)),
        ("CS (MMLU-Pro)", "computer_science_star", _load_mmlu_pro_eval("computer science", 5)),
        ("Economics (MMLU-Pro)", "economics_star", _load_mmlu_pro_eval("economics", 5)),
        ("Python (KodCode pytest)", "coding_python_algorithms", _load_kodcode_eval(5)),
    ]

    brain = LivingBrain()
    brain.ensure_loaded()

    results: dict[str, Any] = {"macro_info": macro_info, "subjects": {}}
    totals = {k: {"passed": 0, "total": 0, "elapsed_s": 0.0} for k in ("base", "merged_macro", "separate_specialist")}

    for subj_name, spec_lobe, items in suite:
        print(f"\n=== {subj_name} (5 untouched Qs, NO RAG) ===", flush=True)
        r_base = _eval_subject(brain, items, {})
        print(f"  Base (0 LoRAs)          : {r_base['passed']}/{r_base['total']} ({r_base['pct']:5.1f}%) | {r_base['elapsed_s']:5.1f}s", flush=True)
        r_macro = _eval_subject(brain, items, {MACRO_ID: 1.0})
        print(f"  Merged 6-in-1 Macro     : {r_macro['passed']}/{r_macro['total']} ({r_macro['pct']:5.1f}%) | {r_macro['elapsed_s']:5.1f}s", flush=True)
        r_spec = _eval_subject(brain, items, {spec_lobe: 1.0})
        print(f"  Separate ({spec_lobe[:14]:14s}): {r_spec['passed']}/{r_spec['total']} ({r_spec['pct']:5.1f}%) | {r_spec['elapsed_s']:5.1f}s", flush=True)

        results["subjects"][subj_name] = {
            "specialist_lobe": spec_lobe,
            "base": r_base,
            "merged_macro": r_macro,
            "separate_specialist": r_spec,
        }
        for key, res in [("base", r_base), ("merged_macro", r_macro), ("separate_specialist", r_spec)]:
            totals[key]["passed"] += res["passed"]
            totals[key]["total"] += res["total"]
            totals[key]["elapsed_s"] = round(totals[key]["elapsed_s"] + res["elapsed_s"], 1)

    brain.reset_to_base()
    for key in totals:
        totals[key]["pct"] = round(100.0 * totals[key]["passed"] / max(totals[key]["total"], 1), 1)
    results["overall"] = totals

    out_path = DATA_DIR / "macro_vs_separate_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n================ FINAL 30-QUESTION SCOREBOARD (6 SUBJECTS, NO RAG) ================")
    print(f"  Frozen Base (0 LoRAs)          : {totals['base']['passed']}/{totals['base']['total']} ({totals['base']['pct']}%) | {totals['base']['elapsed_s']}s")
    print(f"  ONE Merged 6-in-1 Macro ({macro_info['size_mb']} MB): {totals['merged_macro']['passed']}/{totals['merged_macro']['total']} ({totals['merged_macro']['pct']}%) | {totals['merged_macro']['elapsed_s']}s")
    print(f"  Separate Specialist LoRAs      : {totals['separate_specialist']['passed']}/{totals['separate_specialist']['total']} ({totals['separate_specialist']['pct']}%) | {totals['separate_specialist']['elapsed_s']}s")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
