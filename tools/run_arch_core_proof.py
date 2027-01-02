#!/usr/bin/env python3
"""
Codebase Arch-Core LoRA Proof (living-mind repository).

Measures on benchmarks/bench_codebase_arch.py (30 held-out questions verified against live source):
  1) Trains living_mind_arch_core (r=24, INT8 packed, LoRA+ 4x, pack_sequences=False) on the
     focused 8x multi-angle Arch-Core deck (0 overlap with the 30 benchmark questions).
  2) Evaluates closed-book (0% RAG) Base vs living_mind_arch_core on all 30 questions.
  3) Evaluates Repoformer-style Hybrid (living_mind_arch_core + compact SQLite FTS5 symbol lookup)
     as a clearly separated column so pure-weights vs selective-lookup are never conflated.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from benchmarks.bench_codebase_arch import QUESTIONS, grade_answer
from living_mind.brain import LivingBrain
from living_mind.config import DEFAULT_MODEL_ID, LOBES_DIR
from living_mind.factory_trainer import train_int8_cartridge
from living_mind.vault import ExactVault
from tools.build_codebase_arch_core import lookup_symbol


def eval_arch_questions(
    brain: LivingBrain,
    *,
    weights: dict[str, float],
    label: str,
    max_tokens: int = 256,
    fts_index: Path | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    trunc_count = 0
    sys_prompt = (
        "You are an expert on the living-mind repository architecture. "
        "Answer directly with exact file paths, function/class names, constants, or defaults."
    )
    for idx, q in enumerate(QUESTIONS, 1):
        user_msg = q["question"]
        fts_hits = 0
        if fts_index is not None and fts_index.exists():
            hits = lookup_symbol(fts_index, q["question"], limit=3)
            if hits:
                fts_hits = len(hits)
                ctx_lines = [
                    f"- {h['file']}:{h['line']} `{h['name']}` ({h['kind']}): {h.get('signature') or ''} — {(h.get('doc') or '')[:120]}"
                    for h in hits
                ]
                user_msg = "Relevant AST index hits:\n" + "\n".join(ctx_lines) + "\n\nQuestion: " + q["question"]

        res = brain.generate_text(
            messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
            lobe_weights=weights,
            max_tokens=max_tokens,
            temp=0.0,
            enable_thinking=False,
            strip_thinking=True,
            max_think_tokens=None,
        )
        txt = str(res.get("text") or "").strip()
        graded = grade_answer(txt, q)
        ok = bool(graded.get("passed"))
        if res.get("hit_max_tokens"):
            trunc_count += 1
        rows.append(
            {
                "id": q["id"],
                "category": q["category"],
                "passed": ok,
                "pred": txt[:260],
                "matched": graded.get("matched"),
                "missing": graded.get("missing"),
                "fts_hits": fts_hits,
                "tokens": res.get("tokens"),
                "truncation_reason": res.get("truncation_reason"),
            }
        )
        if idx % 10 == 0 or idx == len(QUESTIONS):
            c = sum(1 for r in rows if r["passed"])
            print(f"[{label}] {idx}/{len(QUESTIONS)} acc={c}/{idx} ({100.0*c/idx:.1f}%) trunc={trunc_count}", flush=True)

    passed = sum(1 for r in rows if r["passed"])
    return {
        "label": label,
        "passed": passed,
        "total": len(rows),
        "acc_pct": round(100.0 * passed / max(1, len(rows)), 2),
        "truncation_count": trunc_count,
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Codebase Arch-Core LoRA proof on 30 held-out repo questions.")
    ap.add_argument("--model", default=DEFAULT_MODEL_ID)
    ap.add_argument("--deck", default="/tmp/living_mind_arch_core_deck.jsonl")
    ap.add_argument("--index", default="/tmp/lm_symbol_index.sqlite")
    ap.add_argument("--lobe-id", default="living_mind_arch_core")
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--iters", type=int, default=900)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-cards", type=int, default=900, help="Focus on highest-signal invariants + core modules")
    ap.add_argument("--out", default="results/codebase_arch_core_qwen4.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    raw_cards = [json.loads(ln) for ln in Path(args.deck).read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Prioritize curated arch_invariants + core living_mind/ modules so rank-24 capacity stays <50% saturated
    invariants = [c for c in raw_cards if str(c.get("category", "")).startswith("arch_invariant")]
    core_mods = [c for c in raw_cards if c not in invariants and str(c.get("source_file", "")).startswith("living_mind/")]
    other = [c for c in raw_cards if c not in invariants and c not in core_mods]
    selected = (invariants + core_mods + other)[: args.max_cards]
    sft_pairs = [(c["prompt"], c["completion"]) for c in selected]
    print(f"=== [Arch-Core Proof] Selected {len(sft_pairs)} focused cards ({len(invariants)} invariants + {min(len(core_mods), max(0, args.max_cards - len(invariants)))} core) ===", flush=True)

    brain = LivingBrain(args.model)
    vault = ExactVault()

    # 1) Frozen Base (0% RAG)
    brain.reset_to_base()
    base_res = eval_arch_questions(brain, weights={}, label="base_closed_book", max_tokens=args.max_tokens)

    # 2) Train living_mind_arch_core (r=24, LoRA+ 4x, pack_sequences=False)
    train_res = train_int8_cartridge(
        brain,
        vault,
        lobe_id=args.lobe_id,
        display_name="Living Mind Codebase Arch-Core (8x Multi-Angle)",
        domain="codebase",
        subdomain="living_mind_arch_core",
        sys_prompt=(
            "You are an expert on the living-mind repository architecture. "
            "Answer directly with exact file paths, function/class names, constants, or defaults."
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
    meta_path = LOBES_DIR / args.lobe_id / "lobe_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "lobe_id": args.lobe_id,
                "lobe_class": "codebase",
                "domain_cues": ["living_mind", "living-mind", "openai_gateway", "dsh_bridge", "cartridge_codec", "study_engine", "gpu_lease"],
                "exclude_cues": ["bible", "scripture", "veridian", "mmlu", "chemistry", "biology"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 3) Pure Closed-Book LoRA (0% RAG)
    lora_res = eval_arch_questions(brain, weights={args.lobe_id: 1.0}, label="arch_core_closed_book", max_tokens=args.max_tokens)

    # 4) Hybrid: Arch-Core LoRA + Compact SQLite FTS5 Symbol Lookup (clearly labeled)
    hybrid_res = eval_arch_questions(
        brain,
        weights={args.lobe_id: 1.0},
        label="arch_core_plus_fts5",
        max_tokens=args.max_tokens,
        fts_index=Path(args.index),
    )
    brain.reset_to_base()

    report = {
        "model": args.model,
        "lobe_id": args.lobe_id,
        "n_selected_cards": len(sft_pairs),
        "n_questions": len(QUESTIONS),
        "base_closed_book": base_res,
        "arch_core_closed_book": lora_res,
        "arch_core_plus_fts5": hybrid_res,
        "delta_closed_book_pp": round(lora_res["acc_pct"] - base_res["acc_pct"], 2),
        "delta_hybrid_pp": round(hybrid_res["acc_pct"] - base_res["acc_pct"], 2),
        "train_summary": {k: v for k, v in train_res.items() if k != "loss_history"},
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"=== ARCH-CORE PROOF DONE: Base {base_res['passed']}/30 ({base_res['acc_pct']}%) -> "
        f"Pure LoRA {lora_res['passed']}/30 ({lora_res['acc_pct']}%) -> "
        f"LoRA+FTS5 {hybrid_res['passed']}/30 ({hybrid_res['acc_pct']}%) ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
