#!/usr/bin/env python3
"""
Closed-Book 55K-Word Unseen Book Proof (Veridian Orbital Shipyard Chronicle).

Measures:
  1) Frozen Base Qwen 4 uncapped closed-book accuracy on 60 unseen questions
     (20 forward, 20 reverse, 20 cross-chapter multi-hop).
  2) Trains an isolated INT8 LoRA adapter (r=24, pack_sequences=False) on the
     bidirectional study deck derived from the 55K-word book (0% RAG).
  3) Evaluates the trained LoRA closed-book on the exact same 60 questions,
     recording Forward / Reverse / Multi-Hop accuracy + [LM-TRUNC] telemetry.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from living_mind.brain import LivingBrain
from living_mind.config import DEFAULT_MODEL_ID, LOBES_DIR
from living_mind.factory_trainer import train_int8_cartridge
from living_mind.vault import ExactVault


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.\- ]+", " ", (s or "").lower())).strip()


def grade_veridian_answer(pred: str, item: dict[str, Any]) -> tuple[bool, list[str]]:
    """Strict factual recall grader: checks all required entities/codes in answer."""
    p = _norm(pred)
    if not p:
        return False, ["empty_prediction"]
    # Explicit refusal is always wrong
    for ref in ("i do not know", "i don't know", "cannot answer", "no information", "not provided", "unknown"):
        if ref in p:
            return False, ["refusal"]

    ans = str(item.get("answer") or "")
    cat = str(item.get("category") or "")
    required: list[str] = []

    if cat == "multi_hop":
        # Extract each entity/person/code segment from "X (code Y) and Z (code W)" or similar
        codes = re.findall(r"\b[A-Z]{2,4}-\d{3,5}\b", ans)
        # Extract proper names (Two capitalized words) or key phrases
        names = re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", ans)
        required.extend(_norm(c) for c in codes)
        required.extend(_norm(n) for n in names)
        if not required:
            required = [tok for tok in _norm(ans).split() if len(tok) >= 4][:4]
    elif cat == "reverse":
        # Match chapter number OR chapter title
        m_ch = re.search(r"Chapter\s+(\d+)", ans, re.IGNORECASE)
        title_part = ans.split(":", 1)[1].strip() if ":" in ans else ans
        if m_ch and f"chapter {m_ch.group(1)}" in p:
            return True, []
        if title_part and _norm(title_part) in p:
            return True, []
        required = [_norm(ans)]
    else:
        required = [_norm(ans)]

    missing = [r for r in required if r and r not in p]
    return (len(missing) == 0), missing


def eval_questions(
    brain: LivingBrain,
    questions: list[dict[str, Any]],
    *,
    weights: dict[str, float],
    max_tokens: int = 512,
    label: str = "base",
    enable_thinking_multihop: bool = False,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    by_cat: dict[str, dict[str, int]] = {}
    trunc_count = 0
    empty_count = 0
    total_tokens = 0
    total_s = 0.0

    sys_prompt = (
        "You are answering closed-book factual questions about the Veridian Orbital Shipyard chronicle. "
        "Give a direct, concise factual answer. If you do not know, say 'I do not know'."
    )

    for idx, item in enumerate(questions, 1):
        use_think = bool(enable_thinking_multihop and item.get("category") == "multi_hop")
        res = brain.generate_text(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": item["question"]},
            ],
            lobe_weights=weights,
            max_tokens=(max_tokens * 2 if use_think else max_tokens),
            temp=0.0,
            enable_thinking=use_think,
            strip_thinking=True,
            max_think_tokens=None,
        )
        txt = str(res.get("text") or "").strip()
        ok, missing = grade_veridian_answer(txt, item)
        cat = str(item.get("category") or "unknown")
        by_cat.setdefault(cat, {"correct": 0, "total": 0})
        by_cat[cat]["total"] += 1
        if ok:
            by_cat[cat]["correct"] += 1
        hit_max = bool(res.get("hit_max_tokens"))
        if hit_max:
            trunc_count += 1
        if not txt:
            empty_count += 1
        toks = int(res.get("tokens") or 0)
        el = float(res.get("elapsed_s") or 0.0)
        total_tokens += toks
        total_s += el

        rows.append(
            {
                "id": item.get("id"),
                "category": cat,
                "question": item["question"],
                "expected": item["answer"],
                "pred": txt[:300],
                "correct": ok,
                "missing": missing,
                "tokens": toks,
                "elapsed_s": round(el, 3),
                "hit_max_tokens": hit_max,
                "truncation_reason": res.get("truncation_reason"),
            }
        )
        if idx % 10 == 0 or idx == len(questions):
            corr = sum(1 for r in rows if r["correct"])
            print(
                f"[{label}] {idx}/{len(questions)} acc={corr}/{idx} ({100.0*corr/idx:.1f}%) "
                f"trunc={trunc_count} empty={empty_count}",
                flush=True,
            )

    correct = sum(1 for r in rows if r["correct"])
    n = len(rows)
    return {
        "label": label,
        "correct": correct,
        "total": n,
        "acc_pct": round(100.0 * correct / max(1, n), 2),
        "by_category": {
            k: {
                "correct": v["correct"],
                "total": v["total"],
                "acc_pct": round(100.0 * v["correct"] / max(1, v["total"]), 2),
            }
            for k, v in sorted(by_cat.items())
        },
        "truncation_count": trunc_count,
        "empty_pred_count": empty_count,
        "avg_tokens": round(total_tokens / max(1, n), 1),
        "total_elapsed_s": round(total_s, 2),
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="55K-word unseen book closed-book LoRA proof.")
    ap.add_argument("--model", default=DEFAULT_MODEL_ID)
    ap.add_argument("--bench", default="/tmp/veridian_50k_bench.json")
    ap.add_argument("--deck", default="/tmp/veridian_50k_deck.jsonl")
    ap.add_argument("--lobe-id", default="veridian_50k_book")
    ap.add_argument("--iters", type=int, default=320)
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--enable-thinking-multihop", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--out", default="results/veridian_50k_proof_qwen4.json")
    args = ap.parse_args()

    bench = json.loads(Path(args.bench).read_text(encoding="utf-8"))
    questions = list(bench["questions"])
    deck_rows = [json.loads(ln) for ln in Path(args.deck).read_text(encoding="utf-8").splitlines() if ln.strip()]
    sft_pairs = [(r["prompt"], r["completion"]) for r in deck_rows]

    t0 = time.perf_counter()

    # Single LivingBrain instance for the whole run (never loads two models!)
    brain = LivingBrain(args.model)
    vault = ExactVault()

    # 1) Evaluate frozen Base Qwen 4 (0% RAG, 0 lobes)
    print(f"=== [Veridian 55K Proof] Evaluating Frozen Base on {len(questions)} unseen questions ===", flush=True)
    brain.reset_to_base()
    base_res = eval_questions(brain, questions, weights={}, max_tokens=args.max_tokens, label="base")

    # 2) Train isolated INT8 LoRA on bidirectional study deck (pack_sequences=False, LoRA+ 4x)
    train_res: dict[str, Any] = {"skipped": True}
    if not args.skip_train:
        print(f"=== [Veridian 55K Proof] Training {args.lobe_id} (r={args.rank}, {len(sft_pairs)} cards, iters={args.iters}) ===", flush=True)
        train_res = train_int8_cartridge(
            brain,
            vault,
            lobe_id=args.lobe_id,
            display_name="The Archives of Veridian Orbital Shipyard (55K Unseen Book)",
            domain="books",
            subdomain="veridian_50k_unseen",
            sys_prompt=(
                "You are answering closed-book factual questions about the Veridian Orbital Shipyard chronicle. "
                "Give a direct, concise factual answer."
            ),
            sft_pairs=sft_pairs,
            orpo_pairs=[],
            rank=args.rank,
            scale=2.0,
            iters=args.iters,
            learning_rate=args.lr,
            lora_plus_lambda=4.0,
            pack_sequences=False,
        )
        # Write domain guard metadata so veridian_50k_book only wakes on Veridian queries
        meta_path = LOBES_DIR / args.lobe_id / "lobe_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "lobe_id": args.lobe_id,
                    "lobe_class": "book",
                    "domain_cues": ["veridian", "orbital shipyard", "kestrel docks", "sylra venn", "orin forge"],
                    "exclude_cues": ["bible", "scripture", "python", "mmlu", "chemistry", "physics"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # 3) Evaluate trained LoRA closed-book (0% RAG)
    print(f"=== [Veridian 55K Proof] Evaluating {args.lobe_id} LoRA closed-book on {len(questions)} questions ===", flush=True)
    lora_res = eval_questions(
        brain,
        questions,
        weights={args.lobe_id: 1.0},
        max_tokens=args.max_tokens,
        label=args.lobe_id,
        enable_thinking_multihop=args.enable_thinking_multihop,
    )
    brain.reset_to_base()

    report = {
        "model": args.model,
        "lobe_id": args.lobe_id,
        "book_word_count": bench.get("word_count", 55154),
        "n_questions": len(questions),
        "n_deck_cards": len(sft_pairs),
        "rag_pct": 0,
        "base": base_res,
        "lora": lora_res,
        "delta_pp": round(lora_res["acc_pct"] - base_res["acc_pct"], 2),
        "train_summary": {k: v for k, v in train_res.items() if k != "loss_history"},
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"=== VERIDIAN 55K PROOF DONE: Base {base_res['correct']}/{base_res['total']} ({base_res['acc_pct']}%) -> "
        f"LoRA {lora_res['correct']}/{lora_res['total']} ({lora_res['acc_pct']}%) | Δ={report['delta_pp']:+.1f} pts ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
