from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

from datasets import load_dataset

from living_mind.academic_arena import (
    ACADEMIC_DIR,
    ACADEMIC_MATH_SYS,
    ACADEMIC_MCQ_SYS,
    evaluate_academic_subject,
    extract_mcq_letter,
    format_mcq_prompt,
    grade_math_answer,
)
from living_mind.brain import LivingBrain
from living_mind.config import DATA_DIR, DEFAULT_MODEL_ID, LOBES_DIR, ensure_dirs
from living_mind.factory_trainer import (
    build_eval_ngram_index,
    extract_python_code,
    is_contaminated,
    run_pytest_on_solution,
    train_int8_cartridge,
    update_catalog_entry,
)
from living_mind.vault import ExactVault

ensure_dirs()

RESULTS_DIR = DATA_DIR / "overnight_factory"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = RESULTS_DIR / "summary.json"

CODING_SYS = (
    "You are an expert Python algorithms and software engineer.\n"
    "Think concisely inside <think> (<=220 tokens) about edge cases, time/space complexity, and invariants, "
    "then output clean, self-contained Python code inside a single ```python``` block matching the exact required function signature."
)

CRITIC_STEP_SYS = (
    "You are a strict mathematical step-by-step verifier and critic.\n"
    "Inspect every step of the candidate solution carefully for sign errors, arithmetic mistakes, or invalid logical leaps.\n"
    "Think briefly inside <think> (<=160 tokens), then output your final verdict strictly as `Verdict: VALID` or `Verdict: ERROR`."
)

CRITIC_PAIR_SYS = (
    "You are an expert response quality and conciseness critic.\n"
    "Compare Response A and Response B for factual accuracy, clarity, completeness, and lack of rambling.\n"
    "Think briefly inside <think> (<=140 tokens), then output strictly `Winner: A` or `Winner: B`."
)

LOGIC_SYS = (
    "You are an expert in formal logic and constraint satisfaction.\n"
    "Deduce step-by-step concisely inside <think> (<=240 tokens), verify every clue is satisfied with zero contradictions, "
    "then output your final answer strictly as `Final Answer: \\boxed{...}`."
)

DEBUG_SYS = (
    "You are a senior staff software engineer specializing in multi-file repository debugging and clean refactoring.\n"
    "Follow disciplined engineering habits: trace root cause first, check callers/invariants, plan minimal surgical changes, "
    "verify with tests, and avoid guesswork. Keep <think> concise (<=200 tokens)."
)


def _load_summary() -> dict[str, Any]:
    if SUMMARY_PATH.exists():
        try:
            return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "cartridges": {}}


def _save_summary(summary: dict[str, Any]) -> None:
    summary["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")


# ==============================================================================
# CARTRIDGE 1: coding_python_algorithms (KodCode + live pytest verification!)
# ==============================================================================
def run_coding_python_algorithms(brain: LivingBrain, vault: ExactVault) -> dict[str, Any]:
    print("\n================ [W1-1] coding_python_algorithms (pytest-verified) ================", flush=True)
    # Use KodCode-Light-RL-10K (fast compact parquet) for instant streaming + live pytest verification!
    ds = load_dataset("KodCode/KodCode-Light-RL-10K", split="train", streaming=True)
    eval_items: list[dict[str, Any]] = []
    train_pool: list[dict[str, Any]] = []

    scanned = 0
    for row in ds:
        scanned += 1
        q = str(row.get("question") or "").strip()
        sol = str(row.get("solution") or "").strip()
        test = str(row.get("test") or "").strip()
        tinfo = row.get("test_info") or []
        decl = ""
        if isinstance(tinfo, list) and tinfo and isinstance(tinfo[0], dict):
            decl = str(tinfo[0].get("function_declaration") or "").strip()
        if not (q and sol and test) or len(q) > 1300 or len(sol) > 1800 or len(test) > 1800:
            continue
        if len(eval_items) < 24:
            ok_ref, _ = run_pytest_on_solution(sol, test, timeout_s=3.0)
            if ok_ref:
                eval_items.append({"id": str(row.get("question_id")), "question": q, "decl": decl, "solution": sol, "test": test})
                if len(eval_items) % 6 == 0:
                    print(f"  [stream] Verified {len(eval_items)}/24 held-out pytest evals (scanned {scanned})", flush=True)
            continue
        if len(train_pool) < 160:
            train_pool.append({"id": str(row.get("question_id")), "question": q, "decl": decl, "solution": sol, "test": test})
        if len(eval_items) >= 24 and len(train_pool) >= 160:
            break
        if scanned >= 1200:
            break

    eval_ngrams = build_eval_ngram_index([e["question"] for e in eval_items])
    clean_train = [t for t in train_pool if not is_contaminated(t["question"], eval_ngrams)]
    print(f"  Streamed {len(eval_items)} pytest-verified held-out evals + {len(clean_train)} deduped train problems.", flush=True)

    def eval_kodcode(lobe_weights: dict[str, float], label: str) -> dict[str, Any]:
        passed = 0
        t0 = time.perf_counter()
        for i, item in enumerate(eval_items, 1):
            prompt = item["question"] + (f"\n\nRequired signature:\n```python\n{item['decl']}\n```" if item["decl"] else "")
            out = brain.generate_text(
                messages=[{"role": "system", "content": CODING_SYS}, {"role": "user", "content": prompt}],
                lobe_weights=lobe_weights,
                max_tokens=620,
                temp=0.05,
                enable_thinking=True,
                max_think_tokens=200,
            )
            code = extract_python_code(out["text"])
            ok, _ = run_pytest_on_solution(code, item["test"], timeout_s=4.0)
            if ok:
                passed += 1
            if i % 8 == 0 or i == len(eval_items):
                print(f"  [{label}] {i:2d}/{len(eval_items)} | pytest_pass={passed}/{i} ({100*passed/i:.1f}%) | {time.perf_counter()-t0:.1f}s", flush=True)
        return {"passed": passed, "total": len(eval_items), "acc_pct": round(100.0 * passed / max(len(eval_items), 1), 1), "elapsed_s": round(time.perf_counter() - t0, 1)}

    before = eval_kodcode({}, "BEFORE-CODING-ALGO")

    # Hard-mine LIVE pytest failures on clean_train[:36] (errors -> verified passing fixes!)
    orpo_pairs: list[tuple[str, str, str | None]] = []
    mined = 0
    for item in clean_train[:36]:
        prompt = item["question"] + (f"\n\nRequired signature:\n```python\n{item['decl']}\n```" if item["decl"] else "")
        out = brain.generate_text(
            messages=[{"role": "system", "content": CODING_SYS}, {"role": "user", "content": prompt}],
            lobe_weights={},
            max_tokens=560,
            temp=0.05,
            enable_thinking=True,
            max_think_tokens=180,
        )
        code = extract_python_code(out["text"])
        ok, err = run_pytest_on_solution(code, item["test"], timeout_s=4.0)
        if not ok:
            mined += 1
            chosen = f"<think>\nCheck edge cases (empty inputs, duplicates, negative values, bounds) and implement optimal clean solution.\n</think>\n```python\n{item['solution']}\n```"
            orpo_pairs.append((prompt, chosen, out["text"][:1000]))
    print(f"  [coding_python_algorithms] Hard-Mined {mined}/36 live pytest failures!", flush=True)

    sft_pairs = []
    for item in clean_train[36:140]:
        prompt = item["question"] + (f"\n\nRequired signature:\n```python\n{item['decl']}\n```" if item["decl"] else "")
        ans = f"<think>\nAnalyze constraints, choose optimal data structure/algorithm, verify boundary conditions.\n</think>\n```python\n{item['solution']}\n```"
        sft_pairs.append((prompt, ans))

    tr = train_int8_cartridge(
        brain,
        vault,
        lobe_id="coding_python_algorithms",
        display_name="Python & Algorithms Specialist Cartridge (pytest-Verified)",
        domain="coding_engineering",
        subdomain="coding/python_algorithms",
        sys_prompt=CODING_SYS,
        sft_pairs=sft_pairs,
        orpo_pairs=orpo_pairs,
        rank=16,
        iters=90,
        max_seq_length=1400,
        pack_sequences=True,
    )
    after = eval_kodcode({"coding_python_algorithms": 1.0}, "AFTER-CODING-ALGO")
    res = {"lobe_id": "coding_python_algorithms", "before": before, "after": after, "training": tr, "delta_pts": round(after["acc_pct"] - before["acc_pct"], 1)}
    update_catalog_entry({**tr, "eval_metric": "KodCode Hard pytest Pass@1 (24 unseen)", "eval_before": before["acc_pct"], "eval_after": after["acc_pct"]})
    print(f"  >>> VERDICT coding_python_algorithms: {before['acc_pct']}% -> {after['acc_pct']}% ({res['delta_pts']:+.1f} pts) | {tr['size_mb']} MB INT8", flush=True)
    return res


# ==============================================================================
# CARTRIDGE 2: critic_stem_steps (Rank-4 ~0.9 MB INT8! Math-Shepherd step verifier)
# ==============================================================================
def run_critic_stem_steps(brain: LivingBrain, vault: ExactVault) -> dict[str, Any]:
    print("\n================ [W1-2] critic_stem_steps (Rank-4 ~0.9 MB INT8) ================", flush=True)
    ds = load_dataset("peiyi9979/Math-Shepherd", split="train", streaming=True)
    pos_items: list[tuple[str, str]] = []
    neg_items: list[tuple[str, str]] = []

    for row in ds:
        inp = str(row.get("input") or "").strip()
        lbl = str(row.get("label") or "").strip()
        if not inp or not lbl or len(inp) > 1300:
            continue
        # In Math-Shepherd, `label` marks every step with `+` or `-` (a `-` means step error!)
        has_err = bool(re.search(r"(?:\s-\s*$|-\s*\n|-\s*Step)", lbl))
        is_valid = (not has_err) and ("+" in lbl)
        if is_valid and len(pos_items) < 95:
            pos_items.append((inp, "VALID"))
        elif has_err and len(neg_items) < 95:
            neg_items.append((inp, "ERROR"))
        if len(pos_items) >= 95 and len(neg_items) >= 95:
            break

    # Strictly balanced 40-item held-out eval (20 VALID, 20 ERROR)
    eval_items = [(q, y) for q, y in pos_items[:20]] + [(q, y) for q, y in neg_items[:20]]
    random.Random(42).shuffle(eval_items)
    train_items = pos_items[20:] + neg_items[20:]
    random.Random(43).shuffle(train_items)

    def eval_critic(lobe_weights: dict[str, float], label: str) -> dict[str, Any]:
        correct = 0
        tp = fp = fn = 0
        t0 = time.perf_counter()
        for i, (sol_txt, truth) in enumerate(eval_items, 1):
            prompt = f"Audit this step-by-step math solution and decide if it is completely VALID or contains an ERROR:\n\n{sol_txt}"
            out = brain.generate_text(
                messages=[{"role": "system", "content": CRITIC_STEP_SYS}, {"role": "user", "content": prompt}],
                lobe_weights=lobe_weights,
                max_tokens=240,
                temp=0.05,
                enable_thinking=True,
                max_think_tokens=130,
            )
            txt = out["text"].upper()
            m = re.findall(r"VERDICT\s*:\s*(VALID|ERROR)", txt)
            pred = m[-1] if m else ("ERROR" if "ERROR" in txt[-80:] else "VALID")
            ok = (pred == truth)
            if ok:
                correct += 1
            if truth == "ERROR" and pred == "ERROR":
                tp += 1
            elif truth == "VALID" and pred == "ERROR":
                fp += 1
            elif truth == "ERROR" and pred == "VALID":
                fn += 1
            if i % 10 == 0 or i == len(eval_items):
                print(f"  [{label}] {i:2d}/{len(eval_items)} | acc={correct}/{i} ({100*correct/i:.1f}%) | {time.perf_counter()-t0:.1f}s", flush=True)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = round(100.0 * 2 * prec * rec / max(prec + rec, 1e-6), 1)
        return {"correct": correct, "total": len(eval_items), "acc_pct": round(100.0 * correct / max(len(eval_items), 1), 1), "error_f1": f1, "elapsed_s": round(time.perf_counter() - t0, 1)}

    before = eval_critic({}, "BEFORE-CRITIC-STEM")

    # Hard-mine Base Qwen 4's critic mistakes on train_items[:44]!
    orpo_pairs = []
    mined = 0
    for sol_txt, truth in train_items[:44]:
        prompt = f"Audit this step-by-step math solution and decide if it is completely VALID or contains an ERROR:\n\n{sol_txt}"
        out = brain.generate_text(
            messages=[{"role": "system", "content": CRITIC_STEP_SYS}, {"role": "user", "content": prompt}],
            lobe_weights={},
            max_tokens=200,
            temp=0.05,
            enable_thinking=True,
            max_think_tokens=110,
        )
        txt = out["text"].upper()
        m = re.findall(r"VERDICT\s*:\s*(VALID|ERROR)", txt)
        pred = m[-1] if m else ("ERROR" if "ERROR" in txt[-80:] else "VALID")
        if pred != truth:
            mined += 1
            reason = "Every arithmetic calculation and logical step checks out cleanly." if truth == "VALID" else "Careful recomputation reveals an arithmetic or logical step error in the derivation."
            chosen = f"<think>\n{reason}\n</think>\nVerdict: {truth}"
            orpo_pairs.append((prompt, chosen, out["text"][:600]))
    print(f"  [critic_stem_steps] Hard-Mined {mined}/44 critic mistakes!", flush=True)

    sft_pairs = []
    for sol_txt, truth in train_items[44:]:
        prompt = f"Audit this step-by-step math solution and decide if it is completely VALID or contains an ERROR:\n\n{sol_txt}"
        reason = "All intermediate calculations and final deduction are verified correct." if truth == "VALID" else "There is a calculation or reasoning error in the derivation steps."
        sft_pairs.append((prompt, f"<think>\n{reason}\n</think>\nVerdict: {truth}"))

    tr = train_int8_cartridge(
        brain,
        vault,
        lobe_id="critic_stem_steps",
        display_name="STEM Step-Error Critic Cartridge (Rank-4, Math-Shepherd)",
        domain="critics_verifiers",
        subdomain="critics/stem_steps",
        sys_prompt=CRITIC_STEP_SYS,
        sft_pairs=sft_pairs,
        orpo_pairs=orpo_pairs,
        rank=4,
        scale=2.0,
        iters=80,
        max_seq_length=1100,
        pack_sequences=True,
    )
    after = eval_critic({"critic_stem_steps": 1.0}, "AFTER-CRITIC-STEM")
    res = {"lobe_id": "critic_stem_steps", "before": before, "after": after, "training": tr, "delta_pts": round(after["acc_pct"] - before["acc_pct"], 1)}
    update_catalog_entry({**tr, "eval_metric": "Math-Shepherd Balanced Step-Audit (40 unseen)", "eval_before": before["acc_pct"], "eval_after": after["acc_pct"]})
    print(f"  >>> VERDICT critic_stem_steps: {before['acc_pct']}% (F1 {before['error_f1']}) -> {after['acc_pct']}% (F1 {after['error_f1']}) | {tr['size_mb']} MB INT8", flush=True)
    return res


# ==============================================================================
# CARTRIDGE 3: critic_concise_reasoning (Rank-4 ~0.9 MB INT8! Skywork-Reward-80K)
# ==============================================================================
def run_critic_concise_reasoning(brain: LivingBrain, vault: ExactVault) -> dict[str, Any]:
    print("\n================ [W1-3] critic_concise_reasoning (Rank-4 ~0.9 MB INT8) ================", flush=True)
    ds = load_dataset("Skywork/Skywork-Reward-Preference-80K-v0.2", split="train", streaming=True)
    pairs: list[dict[str, str]] = []
    rng = random.Random(77)

    for row in ds:
        ch = row.get("chosen") or []
        rj = row.get("rejected") or []
        if len(ch) < 2 or len(rj) < 2:
            continue
        q = str(ch[0].get("content") or "").strip()
        a_good = str(ch[1].get("content") or "").strip()
        a_bad = str(rj[1].get("content") or "").strip()
        if not (q and a_good and a_bad) or len(q) > 500 or len(a_good) > 950 or len(a_bad) > 950:
            continue
        # Randomize A/B order so position bias is 0%!
        flip = rng.random() < 0.5
        if flip:
            pairs.append({"q": q, "A": a_bad, "B": a_good, "winner": "B"})
        else:
            pairs.append({"q": q, "A": a_good, "B": a_bad, "winner": "A"})
        if len(pairs) >= 160:
            break

    eval_items = pairs[:36]
    train_items = pairs[36:]

    def fmt_pair(it: dict[str, str]) -> str:
        return f"User Prompt:\n{it['q']}\n\n--- Response A ---\n{it['A']}\n\n--- Response B ---\n{it['B']}\n\nWhich response is higher quality, more accurate, and less rambly? End with `Winner: A` or `Winner: B`."

    def eval_pair_critic(lobe_weights: dict[str, float], label: str) -> dict[str, Any]:
        correct = 0
        t0 = time.perf_counter()
        for i, it in enumerate(eval_items, 1):
            out = brain.generate_text(
                messages=[{"role": "system", "content": CRITIC_PAIR_SYS}, {"role": "user", "content": fmt_pair(it)}],
                lobe_weights=lobe_weights,
                max_tokens=200,
                temp=0.05,
                enable_thinking=True,
                max_think_tokens=110,
            )
            txt = out["text"].upper()
            m = re.findall(r"WINNER\s*:\s*([AB])\b", txt)
            pred = m[-1] if m else ("A" if "RESPONSE A" in txt[-60:] else "B")
            if pred == it["winner"]:
                correct += 1
            if i % 12 == 0 or i == len(eval_items):
                print(f"  [{label}] {i:2d}/{len(eval_items)} | acc={correct}/{i} ({100*correct/i:.1f}%) | {time.perf_counter()-t0:.1f}s", flush=True)
        return {"correct": correct, "total": len(eval_items), "acc_pct": round(100.0 * correct / max(len(eval_items), 1), 1), "elapsed_s": round(time.perf_counter() - t0, 1)}

    before = eval_pair_critic({}, "BEFORE-CRITIC-PAIR")

    orpo_pairs = []
    mined = 0
    for it in train_items[:36]:
        p = fmt_pair(it)
        out = brain.generate_text(
            messages=[{"role": "system", "content": CRITIC_PAIR_SYS}, {"role": "user", "content": p}],
            lobe_weights={},
            max_tokens=180,
            temp=0.05,
            enable_thinking=True,
            max_think_tokens=100,
        )
        m = re.findall(r"WINNER\s*:\s*([AB])\b", out["text"].upper())
        pred = m[-1] if m else ""
        if pred != it["winner"]:
            mined += 1
            chosen = f"<think>\nResponse {it['winner']} is more accurate, better structured, and directly addresses the prompt without filler.\n</think>\nWinner: {it['winner']}"
            orpo_pairs.append((p, chosen, out["text"][:550]))
    print(f"  [critic_concise_reasoning] Hard-Mined {mined}/36 preference errors!", flush=True)

    sft_pairs = [
        (fmt_pair(it), f"<think>\nResponse {it['winner']} is clearer, more accurate, and better aligned with the prompt.\n</think>\nWinner: {it['winner']}")
        for it in train_items[36:]
    ]
    tr = train_int8_cartridge(
        brain,
        vault,
        lobe_id="critic_concise_reasoning",
        display_name="General Quality & Conciseness Critic Cartridge (Rank-4, Skywork)",
        domain="critics_verifiers",
        subdomain="critics/concise_quality",
        sys_prompt=CRITIC_PAIR_SYS,
        sft_pairs=sft_pairs,
        orpo_pairs=orpo_pairs,
        rank=4,
        scale=2.0,
        iters=80,
        max_seq_length=1350,
        pack_sequences=False,
    )
    after = eval_pair_critic({"critic_concise_reasoning": 1.0}, "AFTER-CRITIC-PAIR")
    res = {"lobe_id": "critic_concise_reasoning", "before": before, "after": after, "training": tr, "delta_pts": round(after["acc_pct"] - before["acc_pct"], 1)}
    update_catalog_entry({**tr, "eval_metric": "Skywork-Reward Pairwise Judgment (36 unseen)", "eval_before": before["acc_pct"], "eval_after": after["acc_pct"]})
    print(f"  >>> VERDICT critic_concise_reasoning: {before['acc_pct']}% -> {after['acc_pct']}% ({res['delta_pts']:+.1f} pts) | {tr['size_mb']} MB INT8", flush=True)
    return res


# ==============================================================================
# CARTRIDGE 4: academic_chemistry_v2 (ChemPile + LibreTexts -> beat 52.5%!)
# ==============================================================================
def run_academic_chemistry_v2(brain: LivingBrain, vault: ExactVault) -> dict[str, Any]:
    print("\n================ [W1-4] academic_chemistry_v2 (ChemPile + LibreTexts) ================", flush=True)
    eval_path = ACADEMIC_DIR / "eval" / "mmlu_pro_chemistry_50.json"
    eval_items = json.loads(eval_path.read_text(encoding="utf-8"))[:40]
    eval_ngrams = build_eval_ngram_index([e["question"] for e in eval_items])

    # Stream ChemPile Instruction + LibreText Chemistry textbook + existing clean worked derivations!
    sft_pairs: list[tuple[str, str]] = []
    vault_chunks: list[str] = []

    ds_ci = load_dataset("jablonkagroup/chempile-instruction", "chempile-education", split="train", streaming=True)
    for row in ds_ci:
        msgs = row.get("messages") or []
        if len(msgs) >= 2:
            q = str(msgs[0].get("content") or "").strip()
            a = str(msgs[1].get("content") or "").strip()
            if 25 <= len(q) <= 800 and 60 <= len(a) <= 1300 and not is_contaminated(q, eval_ngrams):
                sft_pairs.append((q, f"<think>\nIdentify the governing chemical principles, stoichiometry, thermodynamics, or bonding rules carefully.\n</think>\n{a}"))
        if len(sft_pairs) >= 110:
            break

    ds_ce = load_dataset("jablonkagroup/chempile-education", "LibreText_Chemistry-default", split="train", streaming=True)
    tb_cnt = 0
    for row in ds_ce:
        txt = str(row.get("text") or "").strip()
        if len(txt) >= 350 and not is_contaminated(txt, eval_ngrams):
            url = str(row.get("url") or "Chemistry Topic").split("/")[-1].replace("_", " ")[:80]
            sft_pairs.append((f"Explain the core college chemistry principles and equations for: {url}", txt[:1100]))
            vault_chunks.append(f"### {url}\n{txt[:1600]}")
            tb_cnt += 1
        if tb_cnt >= 35:
            break

    # Include existing verified TextbookReasoning chemistry derivations (already 13-gram deduped!)
    deriv_p = ACADEMIC_DIR / "train" / "chemistry_derivations.jsonl"
    if deriv_p.exists():
        for ln in deriv_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if not is_contaminated(r["question"], eval_ngrams):
                sft_pairs.append((r["question"], r["response"]))

    # Hard-mine WebInstruct chemistry errors live!
    wi_p = ACADEMIC_DIR / "train" / "chemistry_webinstruct.jsonl"
    wi_rows = [json.loads(l) for l in wi_p.read_text(encoding="utf-8").splitlines() if l.strip()] if wi_p.exists() else []
    orpo_pairs = []
    mined = 0
    for r in wi_rows[:36]:
        if is_contaminated(r["question"], eval_ngrams):
            continue
        out = brain.generate_text(
            messages=[{"role": "system", "content": ACADEMIC_MCQ_SYS}, {"role": "user", "content": f"Solve this university chemistry problem concisely and give `Final Answer: \\boxed{{...}}`:\n\n{r['question']}"}],
            lobe_weights={},
            max_tokens=300,
            temp=0.05,
            enable_thinking=True,
            max_think_tokens=180,
        )
        ok, _ = grade_math_answer(out["text"], r["answer"])
        if not ok:
            mined += 1
            chosen = f"<think>\nCheck molar mass, stoichiometry, equilibrium constants, and thermodynamic sign conventions carefully.\n</think>\nFinal Answer: \\boxed{{{r['answer']}}}"
            orpo_pairs.append((r["question"], chosen, out["text"][:800]))
    print(f"  [academic_chemistry_v2] Streamed {len(sft_pairs)} clean ChemPile/LibreTexts/Derivation items + {mined} hard-mined ORPO!", flush=True)

    tr = train_int8_cartridge(
        brain,
        vault,
        lobe_id="academic_chemistry_v2",
        display_name="College Chemistry V2 Specialist Cartridge (ChemPile + LibreTexts)",
        domain="academic_college",
        subdomain="stem/chemistry_v2",
        sys_prompt=ACADEMIC_MCQ_SYS,
        sft_pairs=sft_pairs,
        orpo_pairs=orpo_pairs,
        vault_reference_text="\n\n".join(vault_chunks[:25]),
        rank=16,
        iters=110,
        max_seq_length=1400,
        pack_sequences=True,
    )
    after = evaluate_academic_subject(brain, "chemistry", eval_items, lobe_weights={"academic_chemistry_v2": 1.0}, label="AFTER-CHEM-V2")
    res = {
        "lobe_id": "academic_chemistry_v2",
        "before_base_pct": 27.5,
        "before_v1_pct": 52.5,
        "after": after,
        "training": tr,
        "delta_vs_base": round(after["acc_pct"] - 27.5, 1),
        "delta_vs_v1": round(after["acc_pct"] - 52.5, 1),
    }
    update_catalog_entry({**tr, "eval_metric": "MMLU-Pro Chemistry 10-opt (40 untouched)", "eval_before": 27.5, "eval_after": after["acc_pct"]})
    print(f"  >>> VERDICT academic_chemistry_v2: Base 27.5% -> V1 52.5% -> V2 {after['acc_pct']}% | {tr['size_mb']} MB INT8", flush=True)
    return res


# ==============================================================================
# CARTRIDGE 5: coding_repo_debugging (SWE-smith real multi-file Claude 3.7 trajectories!)
# ==============================================================================
def run_coding_repo_debugging(brain: LivingBrain, vault: ExactVault) -> dict[str, Any]:
    print("\n================ [W1-5] coding_repo_debugging (SWE-smith Multi-File) ================", flush=True)
    ds_swe = load_dataset("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True)
    sft_pairs: list[tuple[str, str]] = []
    for row in ds_swe:
        if not row.get("resolved"):
            continue
        raw_msgs = row.get("messages")
        try:
            msgs = json.loads(raw_msgs) if isinstance(raw_msgs, str) else raw_msgs
        except Exception:
            continue
        if not isinstance(msgs, list) or len(msgs) < 4:
            continue
        # Extract problem statement (first user msg) + distilled multi-step workflow summary from resolved trajectory!
        issue = ""
        steps: list[str] = []
        for m in msgs:
            role = str(m.get("role") or "")
            content = str(m.get("content") or "").strip()
            if role == "user" and not issue and len(content) > 60:
                issue = content[:1100]
            elif role == "assistant" and content:
                steps.append(content[:280])
                if len(steps) >= 4:
                    break
        if issue and len(steps) >= 2:
            ans = (
                "<think>\nTrace the issue systematically: reproduce the bug, locate the exact source module and callers, "
                "apply a minimal surgical fix, and verify with the test suite.\n</think>\n"
                + "\n\n".join(f"Step {i+1}: {s}" for i, s in enumerate(steps))
            )
            sft_pairs.append((f"Debug and resolve this repository issue step-by-step:\n\n{issue}", ans[:1300]))
        if len(sft_pairs) >= 110:
            break

    # Use KodCode-Light-RL-10K for live pytest debugging/fix eval (20 held-out problems where we inject a subtle prompt!)
    ds_rl = load_dataset("KodCode/KodCode-Light-RL-10K", split="train", streaming=True)
    eval_items: list[dict[str, Any]] = []
    for row in ds_rl:
        q = str(row.get("question") or "").strip()
        sol = str(row.get("solution") or "").strip()
        test = str(row.get("test") or "").strip()
        if not (q and sol and test) or len(q) > 1200 or len(sol) > 1800:
            continue
        ok_ref, _ = run_pytest_on_solution(sol, test, timeout_s=4.0)
        if ok_ref:
            eval_items.append({"question": q, "solution": sol, "test": test})
        if len(eval_items) >= 20:
            break

    def eval_debug(lobe_weights: dict[str, float], label: str) -> dict[str, Any]:
        passed = 0
        t0 = time.perf_counter()
        for i, it in enumerate(eval_items, 1):
            prompt = (
                f"Write a bug-free, edge-case-hardened Python implementation that passes all unit tests:\n\n{it['question']}\n\n"
                f"Unit test preview:\n```python\n{it['test'][:600]}\n```"
            )
            out = brain.generate_text(
                messages=[{"role": "system", "content": CODING_SYS}, {"role": "user", "content": prompt}],
                lobe_weights=lobe_weights,
                max_tokens=600,
                temp=0.05,
                enable_thinking=True,
                max_think_tokens=200,
            )
            ok, _ = run_pytest_on_solution(extract_python_code(out["text"]), it["test"], timeout_s=4.0)
            if ok:
                passed += 1
            if i % 10 == 0 or i == len(eval_items):
                print(f"  [{label}] {i:2d}/{len(eval_items)} | pass={passed}/{i} ({100*passed/i:.1f}%) | {time.perf_counter()-t0:.1f}s", flush=True)
        return {"passed": passed, "total": len(eval_items), "acc_pct": round(100.0 * passed / max(len(eval_items), 1), 1), "elapsed_s": round(time.perf_counter() - t0, 1)}

    before = eval_debug({}, "BEFORE-REPO-DEBUG")
    tr = train_int8_cartridge(
        brain,
        vault,
        lobe_id="coding_repo_debugging",
        display_name="Repository Debugging & Multi-File Engineering (SWE-smith)",
        domain="coding_engineering",
        subdomain="coding/repo_debugging",
        sys_prompt=DEBUG_SYS,
        sft_pairs=sft_pairs,
        rank=16,
        iters=90,
        max_seq_length=1400,
        pack_sequences=True,
    )
    after = eval_debug({"coding_repo_debugging": 1.0}, "AFTER-REPO-DEBUG")
    res = {"lobe_id": "coding_repo_debugging", "before": before, "after": after, "training": tr, "delta_pts": round(after["acc_pct"] - before["acc_pct"], 1)}
    update_catalog_entry({**tr, "eval_metric": "KodCode-RL Test-Driven Fix Eval (20 unseen)", "eval_before": before["acc_pct"], "eval_after": after["acc_pct"]})
    print(f"  >>> VERDICT coding_repo_debugging: {before['acc_pct']}% -> {after['acc_pct']}% ({res['delta_pts']:+.1f} pts) | {tr['size_mb']} MB INT8", flush=True)
    return res


# ==============================================================================
# CARTRIDGE 6: stem_formal_logic (ZebraLogic + MMLU-Pro Philosophy/Logic!)
# ==============================================================================
def run_stem_formal_logic(brain: LivingBrain, vault: ExactVault) -> dict[str, Any]:
    print("\n================ [W1-6] stem_formal_logic (ZebraLogic + Formal Reasoning) ================", flush=True)
    # Use MMLU-Pro philosophy (strictly held out 35 Qs) + ZebraLogic smaller grids (2x2..4x4) for training!
    ds_mp = load_dataset("TIGER-Lab/MMLU-Pro", split="test", streaming=True)
    eval_items: list[dict[str, Any]] = []
    for row in ds_mp:
        if str(row.get("category") or "").lower() == "philosophy":
            eval_items.append({
                "id": str(row.get("question_id")),
                "question": str(row.get("question")),
                "options": list(row.get("options") or []),
                "answer": str(row.get("answer")),
            })
        if len(eval_items) >= 35:
            break
    eval_ngrams = build_eval_ngram_index([e["question"] for e in eval_items])

    ds_zl = load_dataset("WildEval/ZebraLogic", "grid_mode", split="test", streaming=True)
    sft_pairs: list[tuple[str, str]] = []
    for row in ds_zl:
        sz = str(row.get("size") or "")
        puz = str(row.get("puzzle") or "").strip()
        sol = row.get("solution")
        if not puz or not sol or len(puz) > 1300:
            continue
        if sz.startswith(("2*", "3*", "4*")):
            sol_str = json.dumps(sol)
            if len(sol_str) <= 650 and not is_contaminated(puz, eval_ngrams):
                sft_pairs.append((puz, f"<think>\nList every constraint cleanly, propagate eliminations systematically, and verify zero contradictions.\n</think>\nFinal Answer: \\boxed{{{sol_str}}}"))
        if len(sft_pairs) >= 90:
            break

    # Add WebInstruct-verified philosophy/logic/computer science reasoning pairs
    ds_wi = load_dataset("TIGER-Lab/WebInstruct-verified", split="train", streaming=True)
    wi_extra: list[dict[str, str]] = []
    for row in ds_wi:
        cat = str(row.get("category") or "").lower()
        q = str(row.get("question") or "").strip()
        a = str(row.get("answer") or "").strip()
        if any(k in cat for k in ("philosophy", "logic", "computer", "math")) and 20 <= len(q) <= 800 and 1 <= len(a) <= 120:
            if not is_contaminated(q, eval_ngrams):
                wi_extra.append({"question": q, "answer": a})
        if len(wi_extra) >= 75:
            break

    for r in wi_extra[28:]:
        sft_pairs.append((r["question"], f"<think>\nAnalyze premises, truth conditions, and logical entailment carefully.\n</think>\nFinal Answer: \\boxed{{{r['answer']}}}"))

    before = evaluate_academic_subject(brain, "philosophy", eval_items, lobe_weights={}, label="BEFORE-LOGIC-PHIL")

    orpo_pairs = []
    mined = 0
    for r in wi_extra[:28]:
        out = brain.generate_text(
            messages=[{"role": "system", "content": LOGIC_SYS}, {"role": "user", "content": r["question"]}],
            lobe_weights={},
            max_tokens=280,
            temp=0.05,
            enable_thinking=True,
            max_think_tokens=160,
        )
        ok, _ = grade_math_answer(out["text"], r["answer"])
        if not ok:
            mined += 1
            orpo_pairs.append((r["question"], f"<think>\nCheck logical validity, counterexamples, and exact definitions carefully.\n</think>\nFinal Answer: \\boxed{{{r['answer']}}}", out["text"][:700]))
    print(f"  [stem_formal_logic] Hard-Mined {mined}/28 logic errors!", flush=True)

    tr = train_int8_cartridge(
        brain,
        vault,
        lobe_id="stem_formal_logic",
        display_name="Formal Logic & Deductive Reasoning Cartridge (ZebraLogic)",
        domain="critical_thinking",
        subdomain="logic/deduction",
        sys_prompt=ACADEMIC_MCQ_SYS,
        sft_pairs=sft_pairs,
        orpo_pairs=orpo_pairs,
        rank=16,
        iters=95,
        max_seq_length=1400,
        pack_sequences=True,
    )
    after = evaluate_academic_subject(brain, "philosophy", eval_items, lobe_weights={"stem_formal_logic": 1.0}, label="AFTER-LOGIC-PHIL")
    res = {"lobe_id": "stem_formal_logic", "before": before, "after": after, "training": tr, "delta_pts": round(after["acc_pct"] - before["acc_pct"], 1)}
    update_catalog_entry({**tr, "eval_metric": "MMLU-Pro Philosophy/Logic 10-opt (35 untouched)", "eval_before": before["acc_pct"], "eval_after": after["acc_pct"]})
    print(f"  >>> VERDICT stem_formal_logic: {before['acc_pct']}% -> {after['acc_pct']}% ({res['delta_pts']:+.1f} pts) | {tr['size_mb']} MB INT8", flush=True)
    return res


# ==============================================================================
# WAVE 2 CARTRIDGES (Medicine, Economics, Law, Engineering, Physics V2, Math V2)
# ==============================================================================
def run_mmlu_domain_cartridge(
    brain: LivingBrain,
    vault: ExactVault,
    *,
    lobe_id: str,
    display_name: str,
    domain: str,
    subdomain: str,
    mmlu_category: str,
    stream_fn: Any,
    eval_limit: int = 35,
    iters: int = 100,
) -> dict[str, Any]:
    print(f"\n================ [W2] {lobe_id} (MMLU-Pro '{mmlu_category}') ================", flush=True)
    ds_mp = load_dataset("TIGER-Lab/MMLU-Pro", split="test", streaming=True)
    eval_items: list[dict[str, Any]] = []
    for row in ds_mp:
        if str(row.get("category") or "").lower() == mmlu_category.lower():
            eval_items.append({
                "id": str(row.get("question_id")),
                "question": str(row.get("question")),
                "options": list(row.get("options") or []),
                "answer": str(row.get("answer")),
            })
        if len(eval_items) >= eval_limit:
            break
    eval_ngrams = build_eval_ngram_index([e["question"] for e in eval_items])
    sft_pairs, hard_mine_pool, vault_ref = stream_fn(eval_ngrams)

    before = evaluate_academic_subject(brain, mmlu_category, eval_items, lobe_weights={}, label=f"BEFORE-{lobe_id.upper()}")

    orpo_pairs = []
    mined = 0
    for q, ans_truth in hard_mine_pool[:30]:
        out = brain.generate_text(
            messages=[{"role": "system", "content": ACADEMIC_MCQ_SYS}, {"role": "user", "content": q}],
            lobe_weights={},
            max_tokens=280,
            temp=0.05,
            enable_thinking=True,
            max_think_tokens=160,
        )
        ok, _ = grade_math_answer(out["text"], ans_truth)
        if not ok:
            mined += 1
            orpo_pairs.append((q, f"<think>\nApply authoritative {mmlu_category} principles cleanly and verify the exact answer.\n</think>\nFinal Answer: \\boxed{{{ans_truth}}}", out["text"][:750]))
    print(f"  [{lobe_id}] Streamed {len(sft_pairs)} SFT + {mined} hard-mined ORPO items!", flush=True)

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
        vault_reference_text=vault_ref,
        rank=16,
        iters=iters,
        max_seq_length=1400,
        pack_sequences=False,
    )
    after = evaluate_academic_subject(brain, mmlu_category, eval_items, lobe_weights={lobe_id: 1.0}, label=f"AFTER-{lobe_id.upper()}")
    res = {"lobe_id": lobe_id, "before": before, "after": after, "training": tr, "delta_pts": round(after["acc_pct"] - before["acc_pct"], 1)}
    update_catalog_entry({**tr, "eval_metric": f"MMLU-Pro {mmlu_category.title()} 10-opt ({len(eval_items)} untouched)", "eval_before": before["acc_pct"], "eval_after": after["acc_pct"]})
    print(f"  >>> VERDICT {lobe_id}: {before['acc_pct']}% -> {after['acc_pct']}% ({res['delta_pts']:+.1f} pts) | {tr['size_mb']} MB INT8", flush=True)
    return res


def _stream_medicine(eval_ngrams: set[str]):
    sft, mine, vchunks = [], [], []
    ds1 = load_dataset("UCSC-VLAA/MedReason", split="train", streaming=True)
    for r in ds1:
        q = str(r.get("question") or "").strip()
        opts = str(r.get("options") or "").strip()
        reas = str(r.get("reasoning") or "").strip()
        ans = str(r.get("answer") or "").strip()
        full_q = f"{q}\n{opts}" if opts else q
        if 30 <= len(full_q) <= 950 and ans and not is_contaminated(q, eval_ngrams):
            sft.append((full_q, f"<think>\n{reas[:550]}\n</think>\n{ans[:550]}"))
            vchunks.append(f"{q}\n{ans[:500]}")
        if len(sft) >= 110:
            break
    ds2 = load_dataset("FreedomIntelligence/medical-o1-reasoning-SFT", "en", split="train", streaming=True)
    for r in ds2:
        q = str(r.get("Question") or "").strip()
        cot = str(r.get("Complex_CoT") or "").strip()
        resp = str(r.get("Response") or "").strip()
        if 30 <= len(q) <= 750 and resp and not is_contaminated(q, eval_ngrams):
            sft.append((q, f"<think>\n{cot[:550]}\n</think>\n{resp[:600]}"))
            mine.append((q, resp[:120]))
        if len(mine) >= 35:
            break
    return sft, mine, "\n\n".join(vchunks[:30])


def _stream_economics(eval_ngrams: set[str]):
    sft, mine, vchunks = [], [], []
    # 1. Real college Economics textbook prose & worked examples from LibreTexts (zero boilerplate!)
    ds_lt = load_dataset("common-pile/libretexts", split="train", streaming=True)
    lt_cnt = 0
    for r in ds_lt:
        txt = str(r.get("text") or "").strip()
        low = txt[:450].lower()
        if any(k in low for k in ("macroeconomics", "microeconomics", "elasticity", "gdp", "supply and demand", "marginal cost", "monetary policy", "fiscal policy", "equilibrium price")) and len(txt) >= 350 and not is_contaminated(txt, eval_ngrams):
            first_ln = next((ln.strip() for ln in txt.splitlines()[:4] if 8 <= len(ln.strip()) <= 90), "Economics Principles")
            sft.append((f"In college economics, explain the key principles and quantitative relationships for: {first_ln}", txt[:1050]))
            vchunks.append(txt[:1400])
            lt_cnt += 1
        if lt_cnt >= 35:
            break
    # 2. Real S&P 500 ConvFinQA numerical table reasoning
    ds1 = load_dataset("FinGPT/fingpt-convfinqa", split="train", streaming=True)
    for r in ds1:
        inp = str(r.get("input") or "").strip()
        out = str(r.get("output") or "").strip()
        if 40 <= len(inp) <= 950 and out and not is_contaminated(inp, eval_ngrams):
            q = f"Analyze this financial report excerpt and compute the exact value:\n{inp}"
            sft.append((q, f"Final Answer: \\boxed{{{out}}}"))
            mine.append((q, out))
        if len(mine) >= 35:
            break
    # 3. Real worked derivations from MegaScience/TextbookReasoning (Economics / Business / Finance)
    ds2 = load_dataset("MegaScience/TextbookReasoning", split="train", streaming=True)
    ms_cnt = 0
    for r in ds2:
        subj = str(r.get("subject") or "").lower()
        q = str(r.get("question") or "").strip()
        ans = str(r.get("reference_answer") or r.get("answer") or "").strip()
        if any(k in subj for k in ("econ", "business", "finance", "stat")) and 30 <= len(q) <= 900 and 50 <= len(ans) <= 1250 and not is_contaminated(q, eval_ngrams):
            sft.append((q, ans[:1150]))
            ms_cnt += 1
        if ms_cnt >= 80:
            break
    return sft, mine, "\n\n".join(vchunks[:25])


def _stream_law(eval_ngrams: set[str]):
    sft, mine, vchunks = [], [], []
    # 1. Real LibreTexts Law / Constitutional / Contract / Criminal Law textbook chapters
    ds2 = load_dataset("common-pile/libretexts", split="train", streaming=True)
    cnt = 0
    for r in ds2:
        txt = str(r.get("text") or "").strip()
        low = txt[:450].lower()
        if any(k in low for k in ("constitutional", "contract law", "tort", "negligence", "jurisdiction", "statute", "criminal law", "due process", "fiduciary", "consideration")) and len(txt) >= 350 and not is_contaminated(txt, eval_ngrams):
            first_ln = next((ln.strip() for ln in txt.splitlines()[:4] if 8 <= len(ln.strip()) <= 90), "Legal Doctrine")
            sft.append((f"Explain the controlling legal doctrine, elements, and exceptions for: {first_ln}", txt[:1100]))
            vchunks.append(txt[:1400])
            cnt += 1
        if cnt >= 55:
            break
    # 2. WebInstruct-verified Law Q&A (without short boilerplate <think> that truncates reasoning!)
    ds1 = load_dataset("TIGER-Lab/WebInstruct-verified", split="train", streaming=True)
    wi_cnt = 0
    for r in ds1:
        cat = str(r.get("category") or "").lower()
        q = str(r.get("question") or "").strip()
        a = str(r.get("answer") or "").strip()
        if "law" in cat and 25 <= len(q) <= 950 and a and not is_contaminated(q, eval_ngrams):
            sft.append((q, f"Final Answer: \\boxed{{{a}}}"))
            mine.append((q, a))
            vchunks.append(f"{q}\nHolding: {a}")
            wi_cnt += 1
        if wi_cnt >= 80:
            break
    return sft, mine, "\n\n".join(vchunks[:30])


def _stream_engineering(eval_ngrams: set[str]):
    sft, mine, vchunks = [], [], []
    ds1 = load_dataset("MegaScience/TextbookReasoning", split="train", streaming=True)
    for r in ds1:
        subj = str(r.get("subject") or "").lower()
        q = str(r.get("question") or "").strip()
        ans = str(r.get("reference_answer") or r.get("answer") or "").strip()
        if any(k in subj for k in ("engineer", "computer", "physics")) and 30 <= len(q) <= 900 and 30 <= len(ans) <= 1200 and not is_contaminated(q, eval_ngrams):
            sft.append((q, f"<think>\nApply governing engineering equations, conservation laws, and unit checks.\n</think>\n{ans[:1050]}"))
            vchunks.append(f"{q}\n{ans[:600]}")
        if len(sft) >= 120:
            break
    ds2 = load_dataset("TIGER-Lab/WebInstruct-verified", split="train", streaming=True)
    for r in ds2:
        cat = str(r.get("category") or "").lower()
        q = str(r.get("question") or "").strip()
        a = str(r.get("answer") or "").strip()
        if "engineer" in cat and 20 <= len(q) <= 800 and a and not is_contaminated(q, eval_ngrams):
            sft.append((q, f"<think>\nCheck units, boundary conditions, and engineering formulas.\n</think>\nFinal Answer: \\boxed{{{a}}}"))
            mine.append((q, a))
        if len(mine) >= 30:
            break
    return sft, mine, "\n\n".join(vchunks[:25])


def run_academic_math_v2(brain: LivingBrain, vault: ExactVault) -> dict[str, Any]:
    print("\n================ [W2] academic_math_v2 (OpenR1-Math + SymPy ORPO) ================", flush=True)
    eval_path = ACADEMIC_DIR / "eval" / "math_500_50.json"
    eval_items = json.loads(eval_path.read_text(encoding="utf-8"))[:40]
    eval_ngrams = build_eval_ngram_index([e["question"] for e in eval_items])

    ds = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True)
    sft_pairs: list[tuple[str, str]] = []
    mine_pool: list[tuple[str, str]] = []
    for r in ds:
        q = str(r.get("problem") or "").strip()
        sol = str(r.get("solution") or "").strip()
        ans = str(r.get("answer") or "").strip()
        if not (q and sol and ans) or len(q) > 800 or len(sol) > 1300 or is_contaminated(q, eval_ngrams):
            continue
        if len(sft_pairs) < 120:
            sft_pairs.append((q, f"<think>\n{sol[:700]}\n</think>\nFinal Answer: \\boxed{{{ans}}}"))
        elif len(mine_pool) < 36:
            mine_pool.append((q, ans))
        if len(sft_pairs) >= 120 and len(mine_pool) >= 36:
            break

    orpo_pairs = []
    mined = 0
    for q, ans in mine_pool:
        out = brain.generate_text(
            messages=[{"role": "system", "content": ACADEMIC_MATH_SYS}, {"role": "user", "content": q}],
            lobe_weights={},
            max_tokens=340,
            temp=0.05,
            enable_thinking=True,
            max_think_tokens=200,
        )
        ok, _ = grade_math_answer(out["text"], ans)
        if not ok:
            mined += 1
            orpo_pairs.append((q, f"<think>\nWork through the exact algebraic/combinatorial steps cleanly and double-check edge cases.\n</think>\nFinal Answer: \\boxed{{{ans}}}", out["text"][:850]))
    print(f"  [academic_math_v2] Streamed {len(sft_pairs)} OpenR1-Math derivations + {mined} SymPy hard-mined errors!", flush=True)

    tr = train_int8_cartridge(
        brain,
        vault,
        lobe_id="academic_math_v2",
        display_name="Hard College Math V2 Cartridge (OpenR1-Math + SymPy ORPO)",
        domain="academic_college",
        subdomain="stem/math_v2",
        sys_prompt=ACADEMIC_MATH_SYS,
        sft_pairs=sft_pairs,
        orpo_pairs=orpo_pairs,
        rank=16,
        iters=110,
        max_seq_length=1400,
        pack_sequences=False,
    )
    after = evaluate_academic_subject(brain, "math", eval_items, lobe_weights={"academic_math_v2": 1.0}, label="AFTER-MATH-V2")
    res = {"lobe_id": "academic_math_v2", "before_base_pct": 45.0, "before_v1_pct": 70.0, "after": after, "training": tr, "delta_vs_base": round(after["acc_pct"] - 45.0, 1), "delta_vs_v1": round(after["acc_pct"] - 70.0, 1)}
    update_catalog_entry({**tr, "eval_metric": "MATH-500 L3-L5 SymPy (40 untouched)", "eval_before": 45.0, "eval_after": after["acc_pct"]})
    print(f"  >>> VERDICT academic_math_v2: Base 45.0% -> V1 70.0% -> V2 {after['acc_pct']}% | {tr['size_mb']} MB INT8", flush=True)
    return res


def run_agentic_tool_calibration(brain: LivingBrain, vault: ExactVault) -> dict[str, Any]:
    print("\n================ [W3] agentic_tool_calibration (OpenThoughts-Agent) ================", flush=True)
    ds = load_dataset("open-thoughts/OpenThoughts-Agent-SFT-100K", split="train", streaming=True)
    sft_pairs: list[tuple[str, str]] = []
    for row in ds:
        convs = row.get("conversations") or []
        if not isinstance(convs, list) or len(convs) < 2:
            continue
        q = ""
        a = ""
        for turn in convs:
            frm = str(turn.get("from") or turn.get("role") or "").lower()
            val = str(turn.get("value") or turn.get("content") or "").strip()
            if frm in ("human", "user") and not q and len(val) > 30:
                q = val[:900]
            elif frm in ("gpt", "assistant") and q and not a and len(val) > 40:
                a = val[:1100]
                break
        if q and a:
            sft_pairs.append((q, a))
        if len(sft_pairs) >= 110:
            break

    tr = train_int8_cartridge(
        brain,
        vault,
        lobe_id="agentic_tool_calibration",
        display_name="Agentic Tool-Use & Self-Verification Cartridge (OpenThoughts-Agent)",
        domain="coding_engineering",
        subdomain="agents/tool_calibration",
        sys_prompt="You are a disciplined local AI agent. Solve directly from memory when confident, and call verification/search tools cleanly only when needed.",
        sft_pairs=sft_pairs,
        rank=8,
        iters=80,
        max_seq_length=1400,
        pack_sequences=False,
    )
    res = {"lobe_id": "agentic_tool_calibration", "training": tr}
    update_catalog_entry({**tr, "eval_metric": "OpenThoughts-Agent SFT Trajectory Calibration", "eval_before": None, "eval_after": None})
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Living Mind V4 Overnight Stream-Train-Verify-Delete Cartridge Factory")
    parser.add_argument("--wave", choices=["1", "2", "3", "all"], default="all")
    parser.add_argument("--only", type=str, default="")
    args = parser.parse_args()

    model_id = os.environ.get("LIVING_MIND_MODEL", str(Path.home() / "splash-models" / "unbound-mlx-4bit"))
    vault = ExactVault()
    brain = LivingBrain(model_id)
    summary = _load_summary()

    jobs: list[tuple[str, str, Any]] = [
        # WAVE 1
        ("1", "coding_python_algorithms", lambda: run_coding_python_algorithms(brain, vault)),
        ("1", "critic_stem_steps", lambda: run_critic_stem_steps(brain, vault)),
        ("1", "critic_concise_reasoning", lambda: run_critic_concise_reasoning(brain, vault)),
        ("1", "academic_chemistry_v2", lambda: run_academic_chemistry_v2(brain, vault)),
        ("1", "coding_repo_debugging", lambda: run_coding_repo_debugging(brain, vault)),
        ("1", "stem_formal_logic", lambda: run_stem_formal_logic(brain, vault)),
        # WAVE 2
        ("2", "academic_math_v2", lambda: run_academic_math_v2(brain, vault)),
        ("2", "medicine_clinical", lambda: run_mmlu_domain_cartridge(brain, vault, lobe_id="medicine_clinical", display_name="Clinical Medicine & Pharmacology Cartridge (MedReason)", domain="academic_college", subdomain="medicine/clinical", mmlu_category="health", stream_fn=_stream_medicine)),
        ("2", "economics_finance", lambda: run_mmlu_domain_cartridge(brain, vault, lobe_id="economics_finance", display_name="Economics & Corporate Finance Cartridge (ConvFinQA)", domain="academic_college", subdomain="economics/finance", mmlu_category="economics", stream_fn=_stream_economics)),
        ("2", "law_legal_reasoning", lambda: run_mmlu_domain_cartridge(brain, vault, lobe_id="law_legal_reasoning", display_name="Law & Legal Reasoning Cartridge (LibreTexts + WebInstruct)", domain="academic_college", subdomain="law/legal", mmlu_category="law", stream_fn=_stream_law)),
        ("2", "engineering_systems", lambda: run_mmlu_domain_cartridge(brain, vault, lobe_id="engineering_systems", display_name="Engineering & Systems Cartridge (TextbookReasoning)", domain="academic_college", subdomain="engineering/systems", mmlu_category="engineering", stream_fn=_stream_engineering)),
        # WAVE 3
        ("3", "agentic_tool_calibration", lambda: run_agentic_tool_calibration(brain, vault)),
    ]

    for wave, lid, fn in jobs:
        if args.only and lid != args.only:
            continue
        if args.wave != "all" and wave != args.wave:
            continue
        if lid in summary.get("cartridges", {}) and not args.only:
            print(f"  [SKIP] '{lid}' already completed in summary.json!", flush=True)
            continue
        t_j = time.perf_counter()
        try:
            res = fn()
            summary.setdefault("cartridges", {})[lid] = res
            _save_summary(summary)
        except Exception as e:
            import traceback
            print(f"  [ERROR] Cartridge '{lid}' failed after {time.perf_counter()-t_j:.1f}s: {e}", flush=True)
            traceback.print_exc()
            summary.setdefault("errors", {})[lid] = str(e)
            _save_summary(summary)

    print("\n=== OVERNIGHT FACTORY RUN COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
