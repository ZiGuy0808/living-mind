#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional

# Ensure repo root is importable when run as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Pure statistics (CPU-only, no MLX/GPU). These are imported by unit tests.
# ---------------------------------------------------------------------------

def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value via binomial test on discordant pairs.

    Under H0, b | (b+c) ~ Binomial(n=b+c, 0.5). Two-sided p-value is
    2 * P(X <= min(b,c)) for X~Bin(n,0.5), clamped to 1.0.
    Returns 1.0 when there are no discordant pairs.
    """
    b = int(b)
    c = int(c)
    if b < 0 or c < 0:
        raise ValueError(f"b and c must be non-negative, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) for X~Bin(n, 0.5) = sum_{i=0}^{k} C(n,i) / 2^n
    tail = 0.0
    comb = 1.0  # C(n,0)
    for i in range(0, k + 1):
        if i > 0:
            comb = comb * (n - (i - 1)) / i
        tail += comb
    tail = tail / (2 ** n)
    p = 2.0 * tail
    return min(1.0, float(p))


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% (default) Wilson score confidence interval for a proportion.

    Returns (low, high) in [0, 1].
    """
    n = int(n)
    k = int(k)
    if n <= 0:
        return (0.0, 0.0)
    if k < 0 or k > n:
        raise ValueError(f"k must be in [0, n], got k={k}, n={n}")
    z = float(z)
    phat = k / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt((phat * (1.0 - phat) / n) + ((z * z) / (4.0 * n * n)))
    low = max(0.0, center - margin)
    high = min(1.0, center + margin)
    return (float(low), float(high))


def harmonic_mean(values: list[float]) -> float:
    """Harmonic mean of positive values; ignores non-positive entries.

    Returns 0.0 if no positive values remain.
    """
    vals = [float(v) for v in values if float(v) > 0.0]
    if not vals:
        return 0.0
    return float(len(vals) / sum(1.0 / v for v in vals))


def contingency_from_rows(base_rows: list[dict[str, Any]], lora_rows: list[dict[str, Any]]) -> dict[str, int]:
    """Build paired contingency counts from aligned per-question rows.

    Returns dict with a (both right), b (base wrong->lora right), c (base right->lora wrong), d (both wrong).
    """
    if len(base_rows) != len(lora_rows):
        raise ValueError(f"Row length mismatch: base={len(base_rows)} lora={len(lora_rows)}")
    a = b = c = d = 0
    for br, lr in zip(base_rows, lora_rows):
        bok = bool(br.get("ok"))
        lok = bool(lr.get("ok"))
        if bok and lok:
            a += 1
        elif (not bok) and lok:
            b += 1
        elif bok and (not lok):
            c += 1
        else:
            d += 1
    return {"a": a, "b": b, "c": c, "d": d, "n": a + b + c + d}


def summarize_eval_rows(rows: list[dict[str, Any]], *, elapsed_s: float = 0.0, total_tokens: int = 0) -> dict[str, Any]:
    """Compute telemetry summary for one eval run (base or lora)."""
    total = len(rows)
    correct = sum(1 for r in rows if r.get("ok"))
    empty_pred = sum(1 for r in rows if not str(r.get("pred", "")).strip())
    truncated = sum(1 for r in rows if r.get("truncated"))
    think_chopped = sum(1 for r in rows if r.get("think_chopped"))
    box_fallback = sum(1 for r in rows if r.get("box_fallback"))
    answered = max(total - empty_pred, 0)
    acc_pct = round(100.0 * correct / max(total, 1), 4)
    cond_acc_pct = round(100.0 * correct / answered, 4) if answered > 0 else 0.0
    empty_pred_rate = round(empty_pred / max(total, 1), 6)
    truncated_rate = round(truncated / max(total, 1), 6)
    think_chopped_rate = round(think_chopped / max(total, 1), 6)
    avg_tokens = round(total_tokens / max(total, 1), 3)
    tok_per_s = round(total_tokens / max(elapsed_s, 1e-6), 3)
    return {
        "correct": correct,
        "total": total,
        "acc_pct": acc_pct,
        "cond_acc_pct": cond_acc_pct,
        "empty_pred_count": empty_pred,
        "empty_pred_rate": empty_pred_rate,
        "truncated_count": truncated,
        "truncated_rate": truncated_rate,
        "think_chopped_count": think_chopped,
        "think_chopped_rate": think_chopped_rate,
        "box_fallback_count": box_fallback,
        "avg_tokens": avg_tokens,
        "total_tokens": int(total_tokens),
        "elapsed_s": round(float(elapsed_s), 3),
        "tokens_per_s": tok_per_s,
    }


def compute_paired_report(
    *,
    subject: str,
    base_rows: list[dict[str, Any]],
    lora_rows: list[dict[str, Any]],
    base_elapsed_s: float,
    lora_elapsed_s: float,
    base_total_tokens: int,
    lora_total_tokens: int,
    n_requested: int,
    protocol: dict[str, Any],
    control: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compute full paired report with McNemar, Wilson CIs, speed/telemetry."""
    if len(base_rows) != len(lora_rows):
        raise ValueError("base_rows and lora_rows must be aligned and same length")
    cont = contingency_from_rows(base_rows, lora_rows)
    b, c = cont["b"], cont["c"]
    n = cont["n"]
    p_mcnemar = exact_mcnemar_pvalue(b, c)

    base_sum = summarize_eval_rows(base_rows, elapsed_s=base_elapsed_s, total_tokens=base_total_tokens)
    lora_sum = summarize_eval_rows(lora_rows, elapsed_s=lora_elapsed_s, total_tokens=lora_total_tokens)

    base_w = wilson_ci(base_sum["correct"], n)
    lora_w = wilson_ci(lora_sum["correct"], n)

    token_reduction_pct = round(
        100.0 * (base_sum["avg_tokens"] - lora_sum["avg_tokens"]) / max(base_sum["avg_tokens"], 1e-9),
        4,
    )
    wall_speedup = round(base_elapsed_s / max(lora_elapsed_s, 1e-9), 6)
    # Harmonic mean speedup across per-question wall-clock speedups (bt/lt).
    # Fallback to aggregate wall-clock speedup when per-question timings are unavailable.
    per_q_speedups: list[float] = []
    for br, lr in zip(base_rows, lora_rows):
        bt = float(br.get("elapsed_s", 0.0) or 0.0)
        lt = float(lr.get("elapsed_s", 0.0) or 0.0)
        if bt > 0 and lt > 0:
            # wall-clock speedup per question = base_elapsed / lora_elapsed
            per_q_speedups.append(bt / lt)
    harmonic_speedup = round(harmonic_mean(per_q_speedups), 6) if per_q_speedups else round(wall_speedup, 6)

    trunc_delta = abs(base_sum["truncated_rate"] - lora_sum["truncated_rate"])
    confound_warning = bool(
        base_sum["truncated_count"] > 0
        or lora_sum["truncated_count"] > 0
        or base_sum["empty_pred_rate"] > 0.10
        or lora_sum["empty_pred_rate"] > 0.10
        or trunc_delta > 0.0
    )
    if confound_warning:
        print(
            f"[CONFOUND WARNING] {subject}: "
            f"base_empty={base_sum['empty_pred_count']}/{n} (rate={base_sum['empty_pred_rate']:.3f}) "
            f"lora_empty={lora_sum['empty_pred_count']}/{n} (rate={lora_sum['empty_pred_rate']:.3f}) | "
            f"base_trunc={base_sum['truncated_count']}/{n} (rate={base_sum['truncated_rate']:.3f}) "
            f"lora_trunc={lora_sum['truncated_count']}/{n} (rate={lora_sum['truncated_rate']:.3f}) "
            f"|delta_trunc|={trunc_delta:.3f} | "
            f"base_acc={base_sum['acc_pct']:.2f}% cond={base_sum['cond_acc_pct']:.2f}% "
            f"lora_acc={lora_sum['acc_pct']:.2f}% cond={lora_sum['cond_acc_pct']:.2f}% "
            f"think_chopped(base/lora)={base_sum['think_chopped_count']}/{lora_sum['think_chopped_count']}",
            flush=True,
        )

    return {
        "subject": subject,
        "n_requested": int(n_requested),
        "n": n,
        "protocol": protocol,
        "contingency": cont,
        "mcnemar": {
            "b_base_wrong_lora_right": b,
            "c_base_right_lora_wrong": c,
            "discordant_n": b + c,
            "p_value_exact_two_sided": round(p_mcnemar, 10),
            "method": "exact_binomial_two_sided",
        },
        "base": {
            **base_sum,
            "wilson_95_ci": [round(base_w[0], 6), round(base_w[1], 6)],
        },
        "lora": {
            **lora_sum,
            "wilson_95_ci": [round(lora_w[0], 6), round(lora_w[1], 6)],
        },
        "delta": {
            "acc_pct": round(lora_sum["acc_pct"] - base_sum["acc_pct"], 4),
            "cond_acc_pct": round(lora_sum["cond_acc_pct"] - base_sum["cond_acc_pct"], 4),
            "token_reduction_pct": token_reduction_pct,
            "wall_speedup_x": wall_speedup,
            "harmonic_mean_speedup_x": harmonic_speedup,
            "truncated_rate_delta_abs": round(trunc_delta, 6),
        },
        "confound_warning": confound_warning,
        "zero_forgetting_control": control,
    }


def synthetic_paired_outcomes(
    n: int = 20,
    *,
    seed: int = 42,
    base_acc: float = 0.80,
    lora_acc: float = 0.90,
    discordant_bias: float = 0.7,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[int], list[int]]:
    """Deterministic synthetic paired outcomes for dry-run validation.

    Returns (base_rows, lora_rows, base_tokens, lora_tokens) where token lists are per-item.
    """
    rng = random.Random(seed)
    n = int(n)
    base_rows: list[dict[str, Any]] = []
    lora_rows: list[dict[str, Any]] = []
    base_tokens: list[int] = []
    lora_tokens: list[int] = []
    # Construct paired outcomes with controlled marginals approximately.
    for i in range(n):
        # decide discordant vs concordant
        r = rng.random()
        # simple generative scheme: start from base correctness, flip some to create lora lift
        bok = rng.random() < base_acc
        lok = bok
        if bok and rng.random() < (1.0 - discordant_bias) * 0.15:
            lok = False  # base right -> lora wrong
        if (not bok) and rng.random() < discordant_bias * 0.5:
            lok = True   # base wrong -> lora right (lift)
        # ensure approximate lora_acc by nudging
        if not lok and rng.random() < max(0.0, lora_acc - base_acc) * 0.3:
            lok = True
        base_pred = "A" if bok else "B"
        lora_pred = "A" if lok else "B"
        base_rows.append({
            "id": f"synthetic_{i}", "pred": base_pred, "truth": "A", "ok": bok,
            "truncated": False, "think_chopped": False, "box_fallback": False,
            "elapsed_s": 1.2 + rng.random() * 0.2, "n_tokens": 500 + int(rng.random() * 30),
        })
        lora_rows.append({
            "id": f"synthetic_{i}", "pred": lora_pred, "truth": "A", "ok": lok,
            "truncated": False, "think_chopped": False, "box_fallback": False,
            "elapsed_s": 0.5 + rng.random() * 0.1, "n_tokens": 170 + int(rng.random() * 20),
        })
        base_tokens.append(int(base_rows[-1]["n_tokens"]))
        lora_tokens.append(int(lora_rows[-1]["n_tokens"]))
    return base_rows, lora_rows, base_tokens, lora_tokens


def render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    subjects = report.get("subjects", {})
    lines.append("# Uncapped Paired Eval Report")
    lines.append("")
    proto = report.get("protocol", {})
    lines.append("## Protocol")
    lines.append("")
    for k in ["model_id", "max_tokens", "max_think_tokens", "temp", "rag", "tools", "n"]:
        if k in proto:
            lines.append(f"- **{k}**: `{proto[k]}`")
    lines.append("")
    lines.append("## Per-Subject Results")
    lines.append("")
    lines.append("| Subject | n | Base acc | LoRA acc | Delta | McNemar p (exact) | b (B->L) | c (L->B) | Tok red % | Wall x | Harm x | Confound |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for name, s in subjects.items():
        m = s["mcnemar"]
        d = s["delta"]
        lines.append(
            f"| {name} | {s['n']} | {s['base']['acc_pct']:.2f}% | {s['lora']['acc_pct']:.2f}% | "
            f"{d['acc_pct']:+.2f} pp | {m['p_value_exact_two_sided']:.6f} | "
            f"{m['b_base_wrong_lora_right']} | {m['c_base_right_lora_wrong']} | "
            f"{d['token_reduction_pct']:.2f}% | {d['wall_speedup_x']:.3f}x | {d['harmonic_mean_speedup_x']:.3f}x | "
            f"{'YES' if s.get('confound_warning') else 'no'} |"
        )
    lines.append("")
    lines.append("## Wilson 95% CIs")
    lines.append("")
    for name, s in subjects.items():
        bw = s["base"]["wilson_95_ci"]
        lw = s["lora"]["wilson_95_ci"]
        lines.append(f"- **{name}**: base [{bw[0]*100:.2f}%, {bw[1]*100:.2f}%], lora [{lw[0]*100:.2f}%, {lw[1]*100:.2f}%]")
    lines.append("")
    lines.append("## Telemetry")
    lines.append("")
    for name, s in subjects.items():
        b = s["base"]
        l = s["lora"]
        lines.append(
            f"- **{name}**: base empty={b['empty_pred_count']}/{s['n']} trunc={b['truncated_count']}/{s['n']} "
            f"think_chopped={b['think_chopped_count']}/{s['n']} cond_acc={b['cond_acc_pct']:.2f}% | "
            f"lora empty={l['empty_pred_count']}/{s['n']} trunc={l['truncated_count']}/{s['n']} "
            f"think_chopped={l['think_chopped_count']}/{s['n']} cond_acc={l['cond_acc_pct']:.2f}%"
        )
    lines.append("")
    # Render zero-forgetting control from per-subject reports (canonical location).
    zf_rows: list[tuple[str, dict[str, Any]]] = []
    for name, s in subjects.items():
        ctrl = s.get("zero_forgetting_control") if isinstance(s, dict) else None
        if isinstance(ctrl, dict) and ctrl:
            zf_rows.append((name, ctrl))
    # Backward-compat: top-level fallback if no per-subject control found.
    top_ctrl = report.get("zero_forgetting_control")
    if not zf_rows and isinstance(top_ctrl, dict) and top_ctrl:
        zf_rows.append((str(top_ctrl.get("control_subject") or "control"), top_ctrl))
    if zf_rows:
        lines.append("## Zero-Forgetting Control Check")
        lines.append("")
        for subj, ctrl in zf_rows:
            lines.append(f"### {subj}")
            lines.append("")
            lines.append(f"- control_subject: `{ctrl.get('control_subject')}`")
            lines.append(f"- n: `{ctrl.get('n')}`")
            lines.append(f"- base_control_acc_pct: `{ctrl.get('base_control_acc_pct')}`")
            lines.append(f"- lora_loaded_control_acc_pct: `{ctrl.get('lora_loaded_control_acc_pct')}`")
            lines.append(f"- drift_pp: `{ctrl.get('drift_pp')}`")
            lines.append(f"- pass_zero_drift: `{ctrl.get('pass_zero_drift')}`")
            lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Data loading (local-first, no GPU)
# ---------------------------------------------------------------------------

SUBJECT_TO_LOCAL_EVAL = {
    "chemistry": "data_factory/academic/eval/mmlu_pro_chemistry_50.json",
    "physics": "data_factory/academic/eval/mmlu_pro_physics_50.json",
    "biology": "data_factory/academic/eval/mmlu_pro_biology_50.json",
    "math": "data_factory/academic/eval/math_500_50.json",
    # economics has no local 50-file in this worktree snapshot; loader can fall back to HF.
}

SUBJECT_TO_MMLU_CATEGORY = {
    "chemistry": "chemistry",
    "physics": "physics",
    "biology": "biology",
    "economics": "economics",
    "computer_science": "computer science",
    "math": "math",
    "engineering": "engineering",
    "psychology": "psychology",
    "business": "business",
    "history": "history",
    "law": "law",
    "philosophy": "philosophy",
    "health": "health",
}


def _hf_fallback_items(subject: str, n: int, *, seed: int = 42) -> list[dict[str, Any]]:
    """Fetch eval items from HuggingFace for subject (used as fallback/extension)."""
    from datasets import load_dataset  # type: ignore

    subject = str(subject).strip().lower()
    cat = SUBJECT_TO_MMLU_CATEGORY.get(subject, subject)
    items: list[dict[str, Any]] = []
    if cat == "math":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        rows = list(ds)
        rng = random.Random(seed)
        rng.shuffle(rows)
        for i, r in enumerate(rows[: max(n * 2, n)]):
            items.append({
                "id": f"math500_{i}",
                "question": str(r.get("problem") or r.get("question") or ""),
                "answer": str(r.get("answer") or r.get("solution") or ""),
            })
        return items
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    rows = [r for r in ds if str(r.get("category") or "").lower() == cat.lower()]
    rng = random.Random(seed)
    rng.shuffle(rows)
    for i, r in enumerate(rows[: max(n * 2, n)]):
        opts = list(r.get("options") or [])
        ans = str(r.get("answer") or "").strip().upper()
        # MMLU-Pro answer is a letter already; keep it.
        items.append({
            "id": f"mmlu_pro_{subject}_{i}",
            "source": "TIGER-Lab/MMLU-Pro",
            "category": cat,
            "question": str(r.get("question") or ""),
            "options": opts,
            "answer": ans,
            "answer_index": (ord(ans) - ord("A")) if len(ans) == 1 and "A" <= ans <= "J" else None,
        })
    return items


def load_eval_items(subject: str, n: int, *, seed: int = 42) -> list[dict[str, Any]]:
    """Load n held-out eval items for a subject.

    Prefers local JSON files under data_factory/academic/eval/ (same format used by
    academic_arena.evaluate_academic_subject). Falls back to / extends with HuggingFace
    MMLU-Pro whenever local items are missing or insufficient (< n). Deterministic selection by seed.
    """
    subject = str(subject).strip().lower()
    local = SUBJECT_TO_LOCAL_EVAL.get(subject)
    items: list[dict[str, Any]] = []
    if local:
        p = REPO_ROOT / local
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "items" in raw:
                raw = raw["items"]
            items = list(raw)

    if not items and subject == "math":
        # local math file name differs slightly; try known path
        p = REPO_ROOT / "data_factory/academic/eval/math_500_50.json"
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            items = list(raw)

    # Fall back to HF (or extend from HF) whenever we don't have enough items.
    if len(items) < int(n):
        try:
            hf_items = _hf_fallback_items(subject, n, seed=seed)
        except Exception as e:
            if not items:
                raise
            print(f"[EVAL] HF fallback/extension unavailable for {subject} ({e}); using {len(items)} local items", flush=True)
            hf_items = []

        if hf_items:
            seen: set[str] = set()
            def _key(it: dict[str, Any]) -> str:
                q = str(it.get("question") or it.get("problem") or "").strip().lower()
                return q or str(it.get("id") or json.dumps(it, sort_keys=True, ensure_ascii=False))

            merged: list[dict[str, Any]] = []
            for it in list(items) + list(hf_items):
                k = _key(it)
                if not k or k in seen:
                    continue
                seen.add(k)
                merged.append(it)
            items = merged

    # Deterministic selection from available items.
    rng = random.Random(seed)
    indexed = list(items)
    rng.shuffle(indexed)
    selected = indexed[:n]
    # Normalize IDs
    out = []
    for i, it in enumerate(selected):
        row = dict(it)
        row.setdefault("id", f"{subject}_{i}")
        out.append(row)
    return out


def _format_item_prompt(item: dict[str, Any], subject: str) -> tuple[str, bool]:
    """Return (prompt, is_math)."""
    is_math = subject == "math" or ("options" not in item)
    if is_math:
        q = item.get("question") or item.get("problem") or ""
        prompt = f"Question:\n{q}\n\nSolve step by step and end with `Final Answer: \\boxed{{...}}`."
    else:
        from living_mind.academic_arena import format_mcq_prompt
        prompt = format_mcq_prompt(item)
    return prompt, is_math


def _grade_item(item: dict[str, Any], pred_text: str, is_math: bool) -> tuple[bool, str, bool]:
    from living_mind.academic_arena import extract_mcq_letter_with_meta, grade_math_answer_with_meta
    if is_math:
        return grade_math_answer_with_meta(pred_text, str(item.get("answer") or ""))
    pred, box_fallback, _amb = extract_mcq_letter_with_meta(pred_text, len(item.get("options") or []))
    ok = (pred == str(item.get("answer") or "").strip().upper())
    return ok, pred, box_fallback


def run_uncapped_eval(
    brain: Any,
    items: list[dict[str, Any]],
    *,
    subject: str,
    lobe_weights: Optional[dict[str, float]] = None,
    label: str = "EVAL",
    max_tokens: int = 2048,
    max_think_tokens: Optional[int] = None,
    temp: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run uncapped eval (0% RAG, 0 tools) and return rows + summary."""
    from living_mind.academic_arena import ACADEMIC_MCQ_SYS, ACADEMIC_MATH_SYS

    lw = lobe_weights or {}
    rows: list[dict[str, Any]] = []
    total_tokens = 0
    t0 = time.perf_counter()
    for idx, item in enumerate(items, start=1):
        prompt, is_math = _format_item_prompt(item, subject)
        sys_p = ACADEMIC_MATH_SYS if is_math else ACADEMIC_MCQ_SYS
        out = brain.generate_text(
            messages=[
                {"role": "system", "content": sys_p},
                {"role": "user", "content": prompt},
            ],
            lobe_weights=lw,
            max_tokens=max_tokens,
            temp=temp,
            enable_thinking=True,
            max_think_tokens=max_think_tokens,
        )
        txt = str(out.get("text") or "")
        ok, pred, box_fallback = _grade_item(item, txt, is_math)
        truncated = bool(out.get("hit_max_tokens") or out.get("think_chopped") or out.get("unclosed_think") or out.get("truncation_reason"))
        row = {
            "id": item.get("id"),
            "truth": item.get("answer"),
            "pred": pred,
            "ok": bool(ok),
            "box_fallback": bool(box_fallback),
            "truncated": truncated,
            "think_chopped": bool(out.get("think_chopped")),
            "truncation_reason": out.get("truncation_reason"),
            "elapsed_s": float(out.get("elapsed_s") or 0.0),
            "n_tokens": int(out.get("tokens") or 0),
            "raw_tail": txt[-220:],
        }
        rows.append(row)
        total_tokens += int(row["n_tokens"])
        if idx % 10 == 0 or idx == len(items):
            correct = sum(1 for r in rows if r["ok"])
            trunc = sum(1 for r in rows if r["truncated"])
            print(
                f"  [{label}] {idx}/{len(items)} acc={correct}/{idx} ({100.0*correct/idx:.1f}%) "
                f"trunc={trunc} toks={total_tokens} elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
    elapsed_s = time.perf_counter() - t0
    summary = summarize_eval_rows(rows, elapsed_s=elapsed_s, total_tokens=total_tokens)
    summary["label"] = label
    summary["subject"] = subject
    summary["lobe_weights"] = dict(lw)
    return {"summary": summary, "rows": rows}


DEFAULT_LOBE_MAP = {
    "biology": "academic_biology",
    "chemistry": "academic_chemistry",
    "physics": "academic_physics",
    "economics": "economics_star",
    "math": "academic_math",
}


def _parse_lobe_map(entries: list[str]) -> dict[str, str]:
    out = dict(DEFAULT_LOBE_MAP)
    for e in entries or []:
        if "=" not in e:
            raise ValueError(f"--lobe-map entry must be SUBJECT=LOBE_ID, got: {e!r}")
        k, v = e.split("=", 1)
        out[k.strip().lower()] = v.strip()
    return out


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    subjects = [s.strip().lower() for s in args.subjects.split(",") if s.strip()]
    n = int(args.n)
    seed = int(args.seed)
    lobe_map = _parse_lobe_map(args.lobe_map)

    protocol = {
        "model_id": args.model_id,
        "max_tokens": 2048,
        "max_think_tokens": None,
        "temp": 0.0,
        "rag": "0%",
        "tools": 0,
        "n": n,
        "dry_run": True,
    }
    # Verify reference McNemar values explicitly (print evidence).
    ref_cases = [(12, 2), (5, 5), (0, 0)]
    ref_results = {}
    for b, c in ref_cases:
        p = exact_mcnemar_pvalue(b, c)
        ref_results[f"b={b},c={c}"] = round(p, 10)
        print(f"[DRY-RUN] McNemar reference b={b} c={c} -> p={p:.10f}", flush=True)

    report: dict[str, Any] = {"protocol": protocol, "mcnemar_reference_checks": ref_results, "subjects": {}}

    for si, subject in enumerate(subjects):
        # deterministic synthetic paired outcomes per subject
        base_rows, lora_rows, base_toks, lora_toks = synthetic_paired_outcomes(
            n=n,
            seed=seed + si * 1000,
            base_acc=0.80 if subject != "chemistry" else 0.80,
            lora_acc=0.90 if subject != "chemistry" else 0.60,
            discordant_bias=0.8 if subject != "chemistry" else 0.2,
        )
        base_elapsed = sum(float(r["elapsed_s"]) for r in base_rows)
        lora_elapsed = sum(float(r["elapsed_s"]) for r in lora_rows)

        # Synthetic zero-forgetting control: identical outcomes for base-routed-off and lora-loaded
        control_subject = args.control_subject or ("biology" if subject != "biology" else "economics")
        ctrl_base, ctrl_lora_loaded, ctrl_bt, ctrl_lt = synthetic_paired_outcomes(
            n=min(n, 20), seed=seed + 99991, base_acc=0.75, lora_acc=0.75, discordant_bias=0.0
        )
        # Force identical correctness for zero-drift control
        for rb, rl in zip(ctrl_base, ctrl_lora_loaded):
            rl["ok"] = rb["ok"]
            rl["pred"] = rb["pred"]
        ctrl_b_correct = sum(1 for r in ctrl_base if r["ok"])
        ctrl_l_correct = sum(1 for r in ctrl_lora_loaded if r["ok"])
        control = {
            "control_subject": control_subject,
            "n": len(ctrl_base),
            "base_control_acc_pct": round(100.0 * ctrl_b_correct / max(len(ctrl_base), 1), 4),
            "lora_loaded_control_acc_pct": round(100.0 * ctrl_l_correct / max(len(ctrl_lora_loaded), 1), 4),
            "drift_pp": round(100.0 * (ctrl_l_correct - ctrl_b_correct) / max(len(ctrl_base), 1), 4),
            "pass_zero_drift": ctrl_b_correct == ctrl_l_correct,
            "mode": "synthetic_dry_run",
        }

        paired = compute_paired_report(
            subject=subject,
            base_rows=base_rows,
            lora_rows=lora_rows,
            base_elapsed_s=base_elapsed,
            lora_elapsed_s=lora_elapsed,
            base_total_tokens=sum(base_toks),
            lora_total_tokens=sum(lora_toks),
            n_requested=n,
            protocol=protocol,
            control=control,
        )
        paired["lobe_id"] = lobe_map.get(subject, f"academic_{subject}")
        report["subjects"][subject] = paired
        m = paired["mcnemar"]
        print(
            f"[DRY-RUN] {subject}: n={paired['n']} base={paired['base']['acc_pct']:.2f}% lora={paired['lora']['acc_pct']:.2f}% "
            f"delta={paired['delta']['acc_pct']:+.2f}pp p_mcnemar={m['p_value_exact_two_sided']:.6f} "
            f"b={m['b_base_wrong_lora_right']} c={m['c_base_right_lora_wrong']}",
            flush=True,
        )

    return report


def run_real_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Real GPU eval (for Antigravity). DO NOT run without GPU/model availability."""
    from living_mind.brain import LivingBrain
    from living_mind.gpu_lease import OneModelGPULease

    subjects = [s.strip().lower() for s in args.subjects.split(",") if s.strip()]
    n = int(args.n)
    seed = int(args.seed)
    lobe_map = _parse_lobe_map(args.lobe_map)
    control_subject = (args.control_subject or ("biology" if subjects and subjects[0] != "biology" else "economics")).strip().lower()

    protocol = {
        "model_id": args.model_id,
        "max_tokens": 2048,
        "max_think_tokens": None,
        "temp": 0.0,
        "rag": "0%",
        "tools": 0,
        "n": n,
        "dry_run": False,
    }

    brain = LivingBrain(model_id=args.model_id)
    report: dict[str, Any] = {"protocol": protocol, "subjects": {}}
    lease = OneModelGPULease()

    with lease.acquire("bench_uncapped_paired_eval", args.model_id):
        brain.ensure_loaded()
        # Zero-forgetting control: run unrelated control subject with base routed off and with lora loaded.
        control_items = load_eval_items(control_subject, min(n, 50), seed=seed + 99991)
        base_control = run_uncapped_eval(
            brain, control_items, subject=control_subject, lobe_weights={},
            label=f"CONTROL_BASE_{control_subject}", max_tokens=2048, max_think_tokens=None, temp=0.0, seed=seed,
        )

        for si, subject in enumerate(subjects):
            lobe_id = lobe_map.get(subject, f"academic_{subject}")
            items = load_eval_items(subject, n, seed=seed + si * 1000)

            base = run_uncapped_eval(
                brain, items, subject=subject, lobe_weights={},
                label=f"BASE_{subject}", max_tokens=2048, max_think_tokens=None, temp=0.0, seed=seed,
            )
            lora = run_uncapped_eval(
                brain, items, subject=subject, lobe_weights={lobe_id: 1.0},
                label=f"LORA_{subject}", max_tokens=2048, max_think_tokens=None, temp=0.0, seed=seed,
            )

            # Control with lora loaded/active (unrelated subject) to detect forgetting/drift.
            lora_control = run_uncapped_eval(
                brain, control_items, subject=control_subject, lobe_weights={lobe_id: 1.0},
                label=f"CONTROL_LORA_LOADED_{subject}_{control_subject}",
                max_tokens=2048, max_think_tokens=None, temp=0.0, seed=seed,
            )
            b_acc = base_control["summary"]["acc_pct"]
            l_acc = lora_control["summary"]["acc_pct"]
            control = {
                "control_subject": control_subject,
                "n": len(control_items),
                "base_control_acc_pct": b_acc,
                "lora_loaded_control_acc_pct": l_acc,
                "drift_pp": round(l_acc - b_acc, 4),
                "pass_zero_drift": abs(l_acc - b_acc) < 1e-9,
                "mode": "real_eval",
                "lobe_loaded": lobe_id,
            }

            paired = compute_paired_report(
                subject=subject,
                base_rows=base["rows"],
                lora_rows=lora["rows"],
                base_elapsed_s=float(base["summary"]["elapsed_s"]),
                lora_elapsed_s=float(lora["summary"]["elapsed_s"]),
                base_total_tokens=int(base["summary"]["total_tokens"]),
                lora_total_tokens=int(lora["summary"]["total_tokens"]),
                n_requested=n,
                protocol=protocol,
                control=control,
            )
            paired["lobe_id"] = lobe_id
            paired["base_raw_summary"] = base["summary"]
            paired["lora_raw_summary"] = lora["summary"]
            report["subjects"][subject] = paired

    return report


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Uncapped paired Base-vs-LoRA evaluator with exact McNemar (W403).")
    ap.add_argument("--subjects", default="chemistry,economics,physics,biology", help="Comma-separated subjects")
    ap.add_argument("--n", type=int, default=100, help="Questions per subject (default 100)")
    ap.add_argument("--model-id", default="mlx-community/Qwen3.5-35B-A3B-4bit", help="Base model id")
    ap.add_argument("--lobe-map", action="append", default=[], help="Override mapping SUBJECT=LOBE_ID (repeatable)")
    ap.add_argument("--control-subject", default="", help="Unrelated control subject for zero-forgetting check")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default="results/uncapped_paired_eval_w403.json")
    ap.add_argument("--out-md", default="results/uncapped_paired_eval_w403.md")
    ap.add_argument("--dry-run", action="store_true", help="Run synthetic paired outcomes only (0.0 GB GPU)")
    args = ap.parse_args(argv)

    report = run_dry_run(args) if args.dry_run else run_real_eval(args)

    out_json = REPO_ROOT / args.out_json
    out_md = REPO_ROOT / args.out_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = render_markdown_report(report)
    out_md.write_text(md, encoding="utf-8")

    print(f"[W403] Wrote JSON: {out_json}", flush=True)
    print(f"[W403] Wrote Markdown: {out_md}", flush=True)
    # Print compact machine-readable summary line for evidence.
    for name, s in report.get("subjects", {}).items():
        m = s["mcnemar"]
        print(
            f"[SUMMARY] {name} n={s['n']} base={s['base']['acc_pct']:.2f}% lora={s['lora']['acc_pct']:.2f}% "
            f"delta={s['delta']['acc_pct']:+.2f}pp p={m['p_value_exact_two_sided']:.6f} "
            f"b={m['b_base_wrong_lora_right']} c={m['c_base_right_lora_wrong']} "
            f"tok_red={s['delta']['token_reduction_pct']:.2f}% wall_x={s['delta']['wall_speedup_x']:.3f} harm_x={s['delta']['harmonic_mean_speedup_x']:.3f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
