from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

from datasets import load_dataset

from living_mind.academic_arena import (
    ACADEMIC_MCQ_SYS,
    evaluate_academic_subject,
    extract_mcq_letter,
    format_mcq_prompt,
)
from living_mind.brain import LivingBrain
from living_mind.config import DATA_DIR, ensure_dirs
from living_mind.factory_trainer import (
    build_eval_ngram_index,
    is_contaminated,
    train_int8_cartridge,
    update_catalog_entry,
)
from living_mind.vault import ExactVault

ensure_dirs()

RESULTS_DIR = DATA_DIR / "overnight_factory"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = RESULTS_DIR / "summary.json"


def _load_summary() -> dict[str, Any]:
    if SUMMARY_PATH.exists():
        try:
            return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"cartridges": {}}


def _save_summary(summary: dict[str, Any]) -> None:
    summary["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _extract_valid_think_and_answer(raw_text: str, expected_letter: str) -> str | None:
    """Ensure the STaR trace has a real substantive <think> block AND exact Final Answer: \\boxed{X}.
    NOTE: Qwen 4's chat template opens `<think>\\n` inside the prompt, so generated text often starts
    directly with reasoning and closes with `</think>` without repeating `<think>`!
    """
    think = ""
    if "</think>" in raw_text:
        think = raw_text.split("</think>", 1)[0].replace("<think>", "").strip()
    elif "<think>" in raw_text:
        think = raw_text.split("<think>", 1)[1].strip()
    else:
        # Fallback: take reasoning text before Final Answer
        think = raw_text.split("Final Answer", 1)[0].strip()
    if len(think) < 50:
        return None
    if len(think) > 950:
        think = think[:920].rsplit(".", 1)[0] + "."
    return f"<think>\n{think}\n</think>\nFinal Answer: \\boxed{{{expected_letter}}}"


def run_star_domain_cartridge(
    brain: LivingBrain,
    vault: ExactVault,
    *,
    lobe_id: str,
    display_name: str,
    domain: str,
    subdomain: str,
    mmlu_category: str,
    libretexts_keywords: tuple[str, ...],
    eval_n: int = 35,
    train_n: int = 65,
    iters: int = 96,
) -> dict[str, Any]:
    """
    True STaR (Self-Taught Reasoner) + On-Policy Rationalization + Hard-Mined ORPO Cartridge Builder!
    Strictly disjoint train vs held-out test split (13-gram verified, 0% overlap!):
      1. Stream LibreTexts college textbook chapters for conceptual anchoring (25% mix)
      2. Run Qwen 4 on `train_n` disjoint training problems:
         - Correct -> save its REAL concise `<think>` derivation (Reinforcement Fine-Tuning!)
         - Wrong   -> give Qwen 4 the verified answer & rationalize a real step-by-step `<think>`
                      derivation -> pair (Rationalized Chosen vs Wrong Rejected) for On-Policy ORPO!
      3. Seal as `~3.44 MB` INT8 cartridge + evaluate BEFORE vs AFTER on `eval_n` untouched exam Qs!
    """
    print(f"\n================ [W4-STaR] {lobe_id} (MMLU-Pro '{mmlu_category}') ================", flush=True)
    ds_mp = load_dataset("TIGER-Lab/MMLU-Pro", split="test", streaming=True)
    all_cat: list[dict[str, Any]] = []
    for row in ds_mp:
        if str(row.get("category") or "").lower() == mmlu_category.lower():
            all_cat.append(
                {
                    "id": str(row.get("question_id")),
                    "question": str(row.get("question")),
                    "options": list(row.get("options") or []),
                    "answer": str(row.get("answer")),
                }
            )
        if len(all_cat) >= eval_n + train_n + 15:
            break

    # FIRST `eval_n` = strictly untouched held-out benchmark (same 35 Qs as earlier baselines!)
    eval_items = all_cat[:eval_n]
    eval_ngrams = build_eval_ngram_index([e["question"] for e in eval_items])
    train_items = [it for it in all_cat[eval_n:] if not is_contaminated(it["question"], eval_ngrams)][:train_n]
    print(f"  [{lobe_id}] Split: {len(eval_items)} untouched eval Qs | {len(train_items)} strictly disjoint STaR train Qs", flush=True)

    # 1. BEFORE Baseline (Base Qwen 4, 0% RAG)
    before = evaluate_academic_subject(brain, mmlu_category, eval_items, lobe_weights={}, label=f"BEFORE-{lobe_id.upper()}")

    # 2. Stream clean LibreTexts textbook chapters for domain anchoring
    sft_pairs: list[tuple[str, str]] = []
    vault_chunks: list[str] = []
    ds_lt = load_dataset("common-pile/libretexts", split="train", streaming=True)
    tb_cnt = 0
    scanned = 0
    for row in ds_lt:
        scanned += 1
        txt = str(row.get("text") or "").strip()
        low = txt[:500].lower()
        if len(txt) >= 350 and any(k in low for k in libretexts_keywords) and not is_contaminated(txt, eval_ngrams):
            first_ln = next((ln.strip() for ln in txt.splitlines()[:4] if 8 <= len(ln.strip()) <= 90), mmlu_category.title())
            sft_pairs.append((f"In university {mmlu_category}, explain the core concepts and principles for: {first_ln}", txt[:1000]))
            vault_chunks.append(txt[:1400])
            tb_cnt += 1
        if tb_cnt >= 28 or scanned >= 6000:
            break

    # 3. STaR Self-Play + On-Policy Rationalization on strictly disjoint `train_items`!
    orpo_pairs: list[tuple[str, str, str | None]] = []
    star_correct = 0
    star_rationalized = 0
    t_star = time.perf_counter()

    for idx, it in enumerate(train_items, 1):
        prompt = format_mcq_prompt(it)
        out1 = brain.generate_text(
            messages=[{"role": "system", "content": ACADEMIC_MCQ_SYS}, {"role": "user", "content": prompt}],
            lobe_weights={},
            max_tokens=480,
            temp=0.05,
            enable_thinking=True,
            strip_thinking=False,
            max_think_tokens=230,
        )
        pred = extract_mcq_letter(out1["text"], len(it["options"]))
        truth = it["answer"]

        if pred == truth:
            clean_trace = _extract_valid_think_and_answer(out1["text"], truth)
            if clean_trace:
                sft_pairs.append((prompt, clean_trace))
                star_correct += 1
        else:
            # Rationalization step (STaR): reveal the exact verified correct option so Qwen 4 derives a REAL <think> chain!
            opt_idx = ord(truth) - ord("A")
            opt_txt = it["options"][opt_idx] if 0 <= opt_idx < len(it["options"]) else truth
            rat_prompt = (
                f"{prompt}\n\n"
                f"[VERIFIED ANSWER HINT FOR STUDY]: The correct option is {truth} ({opt_txt}). "
                f"Write a crisp, rigorous step-by-step derivation inside <think> (<=220 tokens) explaining WHY option {truth} is correct "
                f"(and why distractors fail), without mentioning any hint, and conclude strictly with `Final Answer: \\boxed{{{truth}}}`."
            )
            out_rat = brain.generate_text(
                messages=[{"role": "system", "content": ACADEMIC_MCQ_SYS}, {"role": "user", "content": rat_prompt}],
                lobe_weights={},
                max_tokens=460,
                temp=0.1,
                enable_thinking=True,
                strip_thinking=False,
                max_think_tokens=220,
            )
            clean_chosen = _extract_valid_think_and_answer(out_rat["text"], truth)
            if clean_chosen:
                orpo_pairs.append((prompt, clean_chosen, out1["text"][:950]))
                star_rationalized += 1

        if idx % 15 == 0 or idx == len(train_items):
            print(
                f"  [STaR {lobe_id}] {idx:2d}/{len(train_items)} | rft_kept={star_correct} | "
                f"rationalized_orpo={star_rationalized} | {time.perf_counter()-t_star:.1f}s",
                flush=True,
            )

    tr = train_int8_cartridge(
        brain,
        vault,
        lobe_id=lobe_id,
        display_name=display_name,
        domain=domain,
        subdomain=subdomain,
        sys_prompt=ACADEMIC_MCQ_SYS,
        sft_pairs=sft_pairs,
        orpo_pairs=orpo_pairs,
        vault_reference_text="\n\n".join(vault_chunks[:20]),
        rank=16,
        iters=iters,
        max_seq_length=1400,
        pack_sequences=False,
        training_method="v4_star_rationalized_orpo_int8",
    )

    after = evaluate_academic_subject(brain, mmlu_category, eval_items, lobe_weights={lobe_id: 1.0}, label=f"AFTER-{lobe_id.upper()}")
    res = {
        "lobe_id": lobe_id,
        "before": before,
        "after": after,
        "training": tr,
        "star_rft": star_correct,
        "star_rationalized_orpo": star_rationalized,
        "delta_pts": round(after["acc_pct"] - before["acc_pct"], 1),
    }
    update_catalog_entry({**tr, "eval_metric": f"MMLU-Pro {mmlu_category.title()} 10-opt ({len(eval_items)} untouched)", "eval_before": before["acc_pct"], "eval_after": after["acc_pct"]})
    print(f"  >>> VERDICT {lobe_id}: {before['acc_pct']}% -> {after['acc_pct']}% ({res['delta_pts']:+.1f} pts) | {tr['size_mb']} MB INT8", flush=True)
    return res


def main() -> None:
    model_id = os.environ.get("LIVING_MIND_MODEL", str(Path.home() / "splash-models" / "unbound-mlx-4bit"))
    vault = ExactVault()
    brain = LivingBrain(model_id)
    summary = _load_summary()

    star_jobs = [
        ("economics_star", "Economics & Finance Specialist Cartridge (STaR + LibreTexts)", "academic_college", "economics/star", "economics", ("macroeconomics", "microeconomics", "elasticity", "gdp", "monetary policy", "marginal cost")),
        ("engineering_star", "Engineering & Systems Specialist Cartridge (STaR + LibreTexts)", "academic_college", "engineering/star", "engineering", ("thermodynamics", "circuit", "voltage", "fluid mechanics", "stress", "strain", "signal processing", "control system")),
        ("psychology_neuroscience", "Psychology & Neuroscience Specialist Cartridge (STaR + LibreTexts)", "academic_college", "psychology/neuro", "psychology", ("psychology", "cognitive", "neuroscience", "synapse", "conditioning", "memory", "perception", "behavior")),
        ("history_civilizations", "World History & Civilizations Specialist Cartridge (STaR + LibreTexts)", "humanities", "history/world", "history", ("empire", "revolution", "treaty", "dynasty", "colonial", "medieval", "constitution", "civilization")),
        ("computer_science_star", "Computer Science & Systems Specialist Cartridge (STaR + LibreTexts)", "coding_engineering", "coding/cs_theory", "computer science", ("algorithm", "complexity", "operating system", "compiler", "database", "network", "binary tree", "recursion")),
    ]

    for lid, dname, dom, sub, cat, kws in star_jobs:
        if lid in summary.get("cartridges", {}):
            print(f"  [SKIP] '{lid}' already completed in summary.json!", flush=True)
            continue
        try:
            res = run_star_domain_cartridge(
                brain,
                vault,
                lobe_id=lid,
                display_name=dname,
                domain=dom,
                subdomain=sub,
                mmlu_category=cat,
                libretexts_keywords=kws,
            )
            summary.setdefault("cartridges", {})[lid] = res
            _save_summary(summary)
        except Exception as e:
            import traceback
            print(f"  [ERROR] STaR '{lid}' failed: {e}", flush=True)
            traceback.print_exc()
            summary.setdefault("errors", {})[lid] = str(e)
            _save_summary(summary)

    print("\n=== WAVE 4 STaR EXPANSION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
