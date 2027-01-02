from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from living_mind.academic_arena import (
    ACADEMIC_DIR,
    evaluate_academic_subject,
    train_academic_subject_lobe,
)
from living_mind.brain import LivingBrain
from living_mind.config import LOBES_DIR
from living_mind.router import GuardedLobeRouter
from living_mind.vault import ExactVault

OUT_DIR = Path("data_qwen4/academic")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = OUT_DIR / "summary.json"

GRADER_VERSION = "academic_arena_v2_2026_01_02"

SUBJECTS = [
    ("physics", "mmlu_pro_physics_50.json", True),
    ("math", "math_500_50.json", True),
    ("chemistry", "mmlu_pro_chemistry_50.json", True),
    ("biology", "mmlu_pro_biology_50.json", False),
]


def _save_summary(data: dict[str, Any]) -> None:
    SUMMARY_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def eval_cache_fingerprint(
    *,
    model_id: str,
    eval_file: Path,
    n_items: int,
    max_tokens: int,
    max_think_tokens: int,
    temp: float,
    sandbox_mode: bool,
    grader_version: str = GRADER_VERSION,
) -> dict[str, Any]:
    return {
        "model_id": str(model_id),
        "eval_file_sha256": _sha256_file(eval_file),
        "n_items": int(n_items),
        "max_tokens": int(max_tokens),
        "max_think_tokens": int(max_think_tokens),
        "temp": float(temp),
        "sandbox_mode": bool(sandbox_mode),
        "grader_version": str(grader_version),
    }


def cache_is_compatible(cached: dict[str, Any] | None, fingerprint: dict[str, Any]) -> bool:
    if not isinstance(cached, dict):
        return False
    return cached.get("fingerprint") == fingerprint


def main() -> None:
    t_all = time.perf_counter()
    vault = ExactVault()
    model_id = os.environ.get("LIVING_MIND_MODEL", str(Path.home() / "splash-models" / "unbound-mlx-4bit"))
    brain = LivingBrain(model_id)
    summary: dict[str, Any] = json.loads(SUMMARY_PATH.read_text()) if SUMMARY_PATH.exists() else {"subjects": {}}
    eval_n = 40  # 40 untouched hard questions x 4 subjects = 160 untouched college exam items!

    for subj, eval_fname, use_py in SUBJECTS:
        eval_path = ACADEMIC_DIR / "eval" / eval_fname
        eval_items = json.loads(eval_path.read_text(encoding="utf-8"))[:eval_n]
        lobe_id = f"academic_{subj}"
        tb_id = f"academic_{subj}_textbook"
        s_rec = summary["subjects"].get(subj, {})

        print(f"\n============================================================", flush=True)
        print(f"SUBJECT: {subj.upper()} ({len(eval_items)} UNTOUCHED {eval_items[0]['source']} QUESTIONS)", flush=True)
        print(f"============================================================", flush=True)

        # Fingerprints for cache safety (refuse stale/mismatched eval reuse).
        fp_base_no_tools = eval_cache_fingerprint(
            model_id=model_id,
            eval_file=eval_path,
            n_items=len(eval_items),
            max_tokens=520,
            max_think_tokens=260 if subj == "math" else 240,
            temp=0.05,
            sandbox_mode=False,
        )
        fp_lora_no_tools = dict(fp_base_no_tools)
        fp_full_system = eval_cache_fingerprint(
            model_id=model_id,
            eval_file=eval_path,
            n_items=len(eval_items),
            max_tokens=560,  # sandbox pass1 budget (out2 uses 320); tracked as mode fingerprint
            max_think_tokens=220,
            temp=0.05,
            sandbox_mode=bool(use_py),
        )

        # 1) BASE (no tools, no vault) — pure baseline
        cached_base = s_rec.get("base_no_tools") or s_rec.get("before_base")
        if cache_is_compatible(cached_base, fp_base_no_tools):
            s_rec["base_no_tools"] = cached_base
            print(f"  [REUSED base_no_tools] {subj}: {cached_base['acc_pct']}% ({cached_base['correct']}/{cached_base['total']})", flush=True)
        else:
            if cached_base is not None:
                print(f"  [LM-CACHE-MISS] {subj} base_no_tools fingerprint mismatch; refusing stale cache reuse.", flush=True)
            b_res = evaluate_academic_subject(
                brain, subj, eval_items, lobe_weights={}, use_python_sandbox=False, label=f"BASE-NO-TOOLS-{subj.upper()}"
            )
            s_rec["base_no_tools"] = {**{k: v for k, v in b_res.items() if k != "rows"}, "fingerprint": fp_base_no_tools}
            (OUT_DIR / f"{subj}_base_no_tools_rows.json").write_text(json.dumps(b_res["rows"], indent=2))
            summary["subjects"][subj] = s_rec
            _save_summary(summary)

        # 2) Train isolated subject cartridge
        if "training" not in s_rec or not (LOBES_DIR / lobe_id / "adapters" / "adapters.safetensors").exists():
            t_res = train_academic_subject_lobe(brain, vault, subj, iters=96, mine_hard_count=28)
            s_rec["training"] = t_res
            summary["subjects"][subj] = s_rec
            _save_summary(summary)
        else:
            print(f"  [REUSED LOBE] {lobe_id} ({s_rec['training']['size_mb']} MB)", flush=True)

        # 3) LoRA (no tools, no vault) — pure LoRA delta vs base_no_tools
        cached_lora = s_rec.get("lora_no_tools") or s_rec.get("after_pure_cartridge")
        if cache_is_compatible(cached_lora, fp_lora_no_tools):
            s_rec["lora_no_tools"] = cached_lora
        else:
            if cached_lora is not None:
                print(f"  [LM-CACHE-MISS] {subj} lora_no_tools fingerprint mismatch; refusing stale cache reuse.", flush=True)
            a_pure = evaluate_academic_subject(
                brain, subj, eval_items, lobe_weights={lobe_id: 1.0}, use_python_sandbox=False, label=f"LORA-NO-TOOLS-{subj.upper()}"
            )
            s_rec["lora_no_tools"] = {**{k: v for k, v in a_pure.items() if k != "rows"}, "fingerprint": fp_lora_no_tools}
            (OUT_DIR / f"{subj}_lora_no_tools_rows.json").write_text(json.dumps(a_pure["rows"], indent=2))
            summary["subjects"][subj] = s_rec
            _save_summary(summary)

        # 4) Full system (LoRA + vault + sandbox) — system delta (NOT pure LoRA)
        cached_full = s_rec.get("lora_tools_vault") or s_rec.get("after_full_system")
        if cache_is_compatible(cached_full, fp_full_system):
            s_rec["lora_tools_vault"] = cached_full
        else:
            if cached_full is not None:
                print(f"  [LM-CACHE-MISS] {subj} lora_tools_vault fingerprint mismatch; refusing stale cache reuse.", flush=True)
            a_full = evaluate_academic_subject(
                brain,
                subj,
                eval_items,
                lobe_weights={lobe_id: 1.0},
                use_python_sandbox=use_py,
                vault=vault,
                vault_book_id=tb_id,
                label=f"LORA-TOOLS-VAULT-{subj.upper()}",
            )
            s_rec["lora_tools_vault"] = {**{k: v for k, v in a_full.items() if k != "rows"}, "fingerprint": fp_full_system}
            (OUT_DIR / f"{subj}_lora_tools_vault_rows.json").write_text(json.dumps(a_full["rows"], indent=2))
            summary["subjects"][subj] = s_rec
            _save_summary(summary)

        # Backward-compat aliases (do not conflate in reports).
        s_rec["before_base"] = s_rec["base_no_tools"]
        s_rec["after_pure_cartridge"] = s_rec["lora_no_tools"]
        s_rec["after_full_system"] = s_rec["lora_tools_vault"]
        s_rec["comparison_2x2"] = {
            "pure_lora_delta_pct": round(s_rec["lora_no_tools"]["acc_pct"] - s_rec["base_no_tools"]["acc_pct"], 2),
            "full_system_delta_pct": round(s_rec["lora_tools_vault"]["acc_pct"] - s_rec["base_no_tools"]["acc_pct"], 2),
            "tools_vault_uplift_over_pure_lora_pct": round(s_rec["lora_tools_vault"]["acc_pct"] - s_rec["lora_no_tools"]["acc_pct"], 2),
        }
        summary["subjects"][subj] = s_rec
        _save_summary(summary)

        print(
            f"  >>> {subj.upper()} (2x2): base_no_tools={s_rec['base_no_tools']['acc_pct']}% | "
            f"lora_no_tools={s_rec['lora_no_tools']['acc_pct']}% (pure LoRA Δ={s_rec['comparison_2x2']['pure_lora_delta_pct']:+.2f}%) | "
            f"lora_tools_vault={s_rec['lora_tools_vault']['acc_pct']}% (system Δ over pure LoRA={s_rec['comparison_2x2']['tools_vault_uplift_over_pure_lora_pct']:+.2f}%)",
            flush=True,
        )

    # ── FINAL CHECK 1: Cross-Subject Auto-Router Accuracy (<10 ms CPU) ──
    print("\n=== CROSS-SUBJECT AUTO-ROUTER CHECK (4 ACADEMIC SUBJECTS + BIBLE + AETHELGARD) ===", flush=True)
    router = GuardedLobeRouter(vault)
    route_tests = [
        ("Calculate the electric flux and Gauss's law field around a charged conducting sphere in university physics", "academic_physics"),
        ("Evaluate the definite integral and Taylor series convergence in college calculus", "academic_math"),
        ("Determine the molar enthalpy of reaction, covalent hybridization, and acid-base titration equilibrium in college chemistry", "academic_chemistry"),
        ("Explain DNA replication, cellular respiration ATP yield, and mitosis in college biology", "academic_biology"),
        ("What exact frequency keeps the Sun-Spire balanced in The Chronicles of Aethelgard?", "the_chronicles_of_aethelgard"),
    ]
    r_hits = 0
    r_rows = []
    for q, exp in route_tests:
        rt = router.route(q)
        woken = [a["book_id"] for a in rt.active_lobes]
        ok = exp in woken
        if ok:
            r_hits += 1
        r_rows.append({"expected": exp, "woken": woken, "route_ms": rt.route_ms, "ok": ok})
        print(f"  [Router {rt.route_ms} ms] expected={exp} -> woken={woken} ({'HIT' if ok else 'MISS'})", flush=True)
    summary["auto_router"] = {"hits": r_hits, "total": len(route_tests), "acc_pct": round(100.0 * r_hits / len(route_tests), 1), "rows": r_rows}

    # ── FINAL CHECK 2: Observed Quick Retention Check (n=5) ──
    print("\n=== Observed Quick Retention Check (n=5) (AETHELGARD + KING JAMES BIBLE) ===", flush=True)
    forget_tests = [
        ("the_chronicles_of_aethelgard", "In The Chronicles of Aethelgard, what exact resonance frequency keeps the Sun-Spire balanced?", ["528"]),
        ("the_chronicles_of_aethelgard", "In The Chronicles of Aethelgard, what penalty did the Amber Codex prescribe for breaking the Resonance Accord?", ["Mistlands"]),
        ("kjv_01_pentateuch", "In Deuteronomy 3:11 (KJV), what material was Og king of Bashan's bedstead made of and how many cubits long was it?", ["iron", "nine"]),
        ("kjv_02_historical", "In Judges 3:31 (KJV), who slew six hundred Philistines and with what weapon?", ["Shamgar", "ox goad"]),
        ("kjv_05_gospels", "In Acts 20:9 (KJV), who fell asleep during Paul's preaching in Troas and fell from which loft?", ["Eutychus", "third"]),
    ]
    f_pass = 0
    retention_rows = []
    for lid, q, exp in forget_tests:
        out = brain.generate_text(
            messages=[{"role": "system", "content": "Answer concisely from your closed-book learned weights."}, {"role": "user", "content": q}],
            lobe_weights={lid: 1.0},
            max_tokens=140,
            temp=0.05,
        )
        text = (out.get("text") or "") if isinstance(out, dict) else str(out)
        ok = all(tok.lower() in text.lower() for tok in exp)
        truncated = bool(isinstance(out, dict) and (out.get("hit_max_tokens") or out.get("truncation_reason") or out.get("think_chopped") or out.get("unclosed_think")))
        if ok:
            f_pass += 1
        row = {
            "lobe_id": lid,
            "question": q,
            "expected_tokens": exp,
            "ok": ok,
            "truncated": truncated,
            "hit_max_tokens": bool(out.get("hit_max_tokens")) if isinstance(out, dict) else False,
            "think_chopped": bool(out.get("think_chopped")) if isinstance(out, dict) else False,
            "truncation_reason": out.get("truncation_reason") if isinstance(out, dict) else None,
            "preview": text.strip()[:110],
        }
        retention_rows.append(row)
        print(f"  [Retention {lid}] {'PASS' if ok else 'FAIL'} trunc={truncated} | {row['preview']}", flush=True)
    summary["observed_quick_retention_check_n5"] = {
        "name": "Observed Quick Retention Check (n=5)",
        "passed": f_pass,
        "total": len(forget_tests),
        "pass_pct": round(100.0 * f_pass / len(forget_tests), 1),
        "truncation_count": sum(1 for r in retention_rows if r["truncated"]),
        "rows": retention_rows,
    }
    # Backward-compat alias; no "0.0% catastrophic forgetting" claim.
    summary["zero_forgetting"] = summary["observed_quick_retention_check_n5"]
    summary["total_elapsed_min"] = round((time.perf_counter() - t_all) / 60.0, 1)
    _save_summary(summary)
    print("\n=== PHASE 2 COLLEGE ACADEMIC MASTERY COMPLETE ===\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
