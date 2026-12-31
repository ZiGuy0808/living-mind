from __future__ import annotations
import os

import json
from pathlib import Path

from living_mind.book_sharding import compress_book_shards_knots
from living_mind.brain import LivingBrain
from living_mind.vault import ExactVault
from tools.study_entire_bible_qwen4 import (
    FUN_FACT_PROMPTS,
    OUT_DIR,
    SHARD_BOOK_RANGES,
    eval_bible_trivia,
    parse_all_66_books,
    verify_trivia_in_kjv,
)


def main() -> None:
    books = parse_all_66_books()
    trivia = verify_trivia_in_kjv(books)
    shard_ids = [s[0] for s in SHARD_BOOK_RANGES]
    vault = ExactVault()
    brain = LivingBrain(os.environ.get("LIVING_MIND_MODEL", str(Path.home() / "splash-models" / "unbound-mlx-4bit")))

    # 1) Re-merge 6 ALREADY-SEALED Bible cartridges with Spectral-Capped Balanced-KnOTS vs Average
    k_spec = compress_book_shards_knots(shard_ids, "kjv_master_spectral_r32", target_rank=32, merge_mode="balanced_sqrt")
    k_avg = compress_book_shards_knots(shard_ids, "kjv_master_avg_r32", target_rank=32, merge_mode="average")
    print(f"[Spectral Balanced-KnOTS r=32] {json.dumps(k_spec)}", flush=True)
    print(f"[Average KnOTS r=32]           {json.dumps(k_avg)}", flush=True)

    # 2) Test Spectral-Capped Balanced-KnOTS & Average Master on 20 Hard KJV Trivia (0% RAG!)
    res_spec = eval_bible_trivia(brain, trivia, lambda it: {"kjv_master_spectral_r32": 1.0}, "SPECTRAL-KnOTS-r32")
    res_avg = eval_bible_trivia(brain, trivia, lambda it: {"kjv_master_avg_r32": 1.0}, "AVERAGE-KnOTS-r32")
    print(f"[SPECTRAL-KnOTS r=32] {res_spec['passed']}/{res_spec['total']} ({res_spec['pass_pct']}%) | Fact Recall={res_spec['fact_recall_pct']}%", flush=True)
    print(f"[AVERAGE-KnOTS  r=32] {res_avg['passed']}/{res_avg['total']} ({res_avg['pass_pct']}%) | Fact Recall={res_avg['fact_recall_pct']}%", flush=True)

    # 3) Test Direct Isolated Shards with max_tokens=240 on the 20 Hard Trivia (so Proverbs 30:24-28 isn't cut off!)
    res_direct_rows = []
    passed = 0
    matched_tot = 0
    expected_tot = 0
    for it in trivia:
        out = brain.generate_text(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Living Mind operating in PURE CLOSED-BOOK WEIGHTS MODE (0% RAG lookup). "
                        "Answer King James Bible (KJV) trivia with exact KJV names, numbers, spellings, and chapter:verse facts concisely."
                    ),
                },
                {"role": "user", "content": it["question"]},
            ],
            lobe_weights={it["shard"]: 1.0},
            max_tokens=260,
            temp=0.05,
        )
        from tools.study_entire_bible_qwen4 import _check_answer
        ok, matched, missed = _check_answer(out["text"], it)
        if ok:
            passed += 1
        matched_tot += len(matched)
        expected_tot += 1 if it.get("any_expected") else len(it["expected"])
        res_direct_rows.append({"id": it["id"], "book": it["book"], "ok": ok, "matched": matched, "missed": missed, "swap_ms": out["swap_info"]["swap_ms"], "answer": out["text"].strip()[:320]})
        print(f"  [DIRECT-SHARD-260] {it['id']:24s}: {'PASS' if ok else 'FAIL'} | matched={matched} missed={missed}", flush=True)

    direct_summary = {
        "passed": passed,
        "total": len(trivia),
        "pass_pct": round(100.0 * passed / len(trivia), 1),
        "fact_recall_pct": round(100.0 * min(matched_tot, expected_tot) / max(expected_tot, 1), 1),
    }
    print(f"[DIRECT 6 SHARDS (260 tok)] {direct_summary['passed']}/{direct_summary['total']} ({direct_summary['pass_pct']}%) | Fact Recall={direct_summary['fact_recall_pct']}%", flush=True)

    # 4) Rich Fun-Fact Deep Dives using Primary Mode (Matching Direct Shard + 0.07s Exact Lossless Vault + Quote Gate!)
    fun_targets = [
        (FUN_FACT_PROMPTS[0][0], FUN_FACT_PROMPTS[0][1], {"kjv_06_epistles_rev": 1.0}),
        (FUN_FACT_PROMPTS[1][0], FUN_FACT_PROMPTS[1][1], {"kjv_02_historical": 1.0}),
        (FUN_FACT_PROMPTS[2][0], FUN_FACT_PROMPTS[2][1], {"kjv_05_gospels": 1.0}),
    ]
    fun_out = []
    for title, prompt, lw in fun_targets:
        hits, v_ms = vault.search(prompt, book_ids=shard_ids, top_k=4)
        ctx = "\n".join(f"[{h.book_title}] {h.text}" for h in hits[:3])
        out = brain.generate_text(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Living Mind with the entire King James Bible mastered across your cartridges + Exact Lossless Vault. "
                        "Share engaging, accurate, plain-English fun facts grounded in the exact KJV verses below. "
                        "Whenever you place words in double quotes, copy them verbatim from the KJV passages provided."
                    ),
                },
                {"role": "user", "content": f"EXACT VAULT PASSAGES:\n{ctx}\n\nUSER QUESTION:\n{prompt}"},
            ],
            lobe_weights=lw,
            max_tokens=360,
            temp=0.2,
        )
        qchecks = vault.verify_quotes(out["text"], book_ids=shard_ids)
        verified_q = sum(1 for q in qchecks if q["verified"])
        fun_out.append(
            {
                "title": title,
                "lobe": list(lw.keys())[0],
                "vault_ms": v_ms,
                "swap_ms": out["swap_info"]["swap_ms"],
                "tok_per_s": out["tok_per_s"],
                "quotes_verified": f"{verified_q}/{len(qchecks)}",
                "quote_checks": qchecks,
                "answer": out["text"].strip(),
            }
        )
        print(f"\n  [Fun Fact: {title}] lobe={list(lw.keys())[0]} | vault={v_ms} ms | swap={out['swap_info']['swap_ms']} ms | quotes_verified={verified_q}/{len(qchecks)}", flush=True)
        print(out["text"].strip()[:500], flush=True)

    # Update summary.json cleanly!
    summary = json.loads((OUT_DIR / "summary.json").read_text()) if (OUT_DIR / "summary.json").exists() else {}
    summary.update(
        {
            "after_6_shards_closed_book": direct_summary,
            "after_shards_rows": res_direct_rows,
            "knots_spectral_r32": k_spec,
            "knots_avg_r32": k_avg,
            "after_spectral_knots_r32": {"passed": res_spec["passed"], "total": res_spec["total"], "pass_pct": res_spec["pass_pct"], "fact_recall_pct": res_spec["fact_recall_pct"]},
            "after_avg_knots_r32": {"passed": res_avg["passed"], "total": res_avg["total"], "pass_pct": res_avg["pass_pct"], "fact_recall_pct": res_avg["fact_recall_pct"]},
            "fun_facts": fun_out,
        }
    )
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== UPDATED FULL 66-BOOK BIBLE SUMMARY ===\n" + json.dumps({k: v for k, v in summary.items() if k not in ("before_rows", "after_shards_rows", "fun_facts")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
