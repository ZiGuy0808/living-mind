from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from datasets import load_dataset

OUT_ROOT = Path("data_factory/academic")
EVAL_DIR = OUT_ROOT / "eval"
TEXTBOOK_DIR = OUT_ROOT / "textbooks"
TRAIN_DIR = OUT_ROOT / "train"
for d in (EVAL_DIR, TEXTBOOK_DIR, TRAIN_DIR):
    d.mkdir(parents=True, exist_ok=True)


def _norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _build_13grams(texts: list[str]) -> set[tuple[str, ...]]:
    grams: set[tuple[str, ...]] = set()
    for t in texts:
        ws = _norm_words(t)
        for i in range(max(0, len(ws) - 12)):
            grams.add(tuple(ws[i : i + 13]))
    return grams


def _is_contaminated(text: str, eval_grams: set[tuple[str, ...]], eval_exact: set[str]) -> bool:
    norm = " ".join(_norm_words(text))
    if not norm or norm in eval_exact:
        return True
    ws = norm.split()
    for i in range(max(0, len(ws) - 12)):
        if tuple(ws[i : i + 13]) in eval_grams:
            return True
    return False


def fetch_eval_benchmarks() -> tuple[dict[str, list[dict[str, Any]]], set[tuple[str, ...]], set[str]]:
    print("=== 1) STREAMING UNTOUCHED HELD-OUT EVAL BENCHMARKS (ZERO TRAINING!) ===", flush=True)
    eval_sets: dict[str, list[dict[str, Any]]] = {
        "physics": [],
        "chemistry": [],
        "biology": [],
        "math": [],
    }

    # A) MMLU-Pro test split: 50 physics, 50 chemistry, 50 biology
    ds_mmlu = load_dataset("TIGER-Lab/MMLU-Pro", split="test", streaming=True)
    for row in ds_mmlu:
        cat = str(row.get("category", "")).lower().strip()
        if cat in ("physics", "chemistry", "biology") and len(eval_sets[cat]) < 50:
            eval_sets[cat].append(
                {
                    "id": f"mmlu_pro_{cat}_{row['question_id']}",
                    "source": "TIGER-Lab/MMLU-Pro",
                    "category": cat,
                    "question": row["question"],
                    "options": list(row["options"]),
                    "answer": str(row["answer"]).strip().upper(),
                    "answer_index": int(row["answer_index"]),
                }
            )
        if all(len(eval_sets[k]) >= 50 for k in ("physics", "chemistry", "biology")):
            break

    # B) MATH-500 test split: 50 hard Level 3-5 problems (balanced across subjects)
    ds_math = load_dataset("HuggingFaceH4/MATH-500", split="test", streaming=True)
    for row in ds_math:
        lvl = int(row.get("level", 1))
        if lvl >= 3 and len(eval_sets["math"]) < 50:
            eval_sets["math"].append(
                {
                    "id": str(row.get("unique_id", f"math500_{len(eval_sets['math'])}")),
                    "source": "HuggingFaceH4/MATH-500",
                    "category": "math",
                    "subject": str(row.get("subject", "")),
                    "level": lvl,
                    "question": row["problem"],
                    "answer": str(row["answer"]).strip(),
                }
            )
        if len(eval_sets["math"]) >= 50:
            break

    for cat, items in eval_sets.items():
        fname = "math_500_50.json" if cat == "math" else f"mmlu_pro_{cat}_50.json"
        (EVAL_DIR / fname).write_text(json.dumps(items, indent=2), encoding="utf-8")
        print(f"  Saved {len(items)} untouched eval items -> {EVAL_DIR / fname}", flush=True)

    all_q_texts = [x["question"] for items in eval_sets.values() for x in items]
    eval_grams = _build_13grams(all_q_texts)
    eval_exact = {" ".join(_norm_words(t)) for t in all_q_texts}
    print(f"  Built 13-gram contamination shield: {len(eval_grams):,} n-grams across {len(all_q_texts)} held-out questions!", flush=True)
    return eval_sets, eval_grams, eval_exact


def fetch_openstax_textbooks() -> dict[str, dict[str, Any]]:
    print("\n=== 2) STREAMING CLEAN OPENSTAX COLLEGE TEXTBOOKS (CC-BY 4.0) ===", flush=True)
    # Map book title keywords cleanly to our 4 isolated subjects
    subj_rules = {
        "physics": ("university physics", "college physics", "astronomy"),
        "math": ("calculus", "algebra", "precalculus", "introductory statistics", "contemporary mathematics"),
        "chemistry": ("chemistry",),
        "biology": ("biology", "anatomy and physiology", "microbiology"),
    }
    buckets: dict[str, list[str]] = {k: [] for k in subj_rules}
    books_used: dict[str, list[str]] = {k: [] for k in subj_rules}
    char_caps = {k: 180_000 for k in subj_rules}  # ~30,000 words of dense college textbook chapters per subject!
    cur_chars = {k: 0 for k in subj_rules}

    ds = load_dataset("HuggingFaceTB/openstax_paragraphs", split="train", streaming=True)
    for row in ds:
        if str(row.get("language", "en")).lower() != "en":
            continue
        title = str(row.get("book_title", "")).strip()
        t_low = title.lower()
        matched_subj = None
        for subj, kws in subj_rules.items():
            if any(kw in t_low for kw in kws):
                matched_subj = subj
                break
        if not matched_subj or cur_chars[matched_subj] >= char_caps[matched_subj]:
            continue

        books_used[matched_subj].append(title)
        ch_list = row.get("chapters") or []
        parts = [f"# {title}\n"]
        for ch in ch_list:
            ctitle = str(ch.get("title", "")).strip()
            if not ctitle or ctitle.lower() in ("preface", "index", "appendix"):
                continue
            sections = ch.get("sections") or []
            sec_buf = []
            for sec in sections:
                stitle = str(sec.get("title", "")).strip()
                para = str(sec.get("paragraph", "")).strip()
                if len(para) < 120:
                    continue
                sec_buf.append(f"### {stitle}\n{para}\n")
                if sum(len(x) for x in sec_buf) > 4500:
                    break
            if sec_buf:
                block = f"## {ctitle}\n" + "\n".join(sec_buf)
                parts.append(block)
                if sum(len(x) for x in parts) + cur_chars[matched_subj] >= char_caps[matched_subj]:
                    break
        joined = "\n".join(parts)
        buckets[matched_subj].append(joined)
        cur_chars[matched_subj] += len(joined)

    reports = {}
    for subj, docs in buckets.items():
        full_md = "\n\n".join(docs)
        fp = TEXTBOOK_DIR / f"{subj}_openstax.md"
        fp.write_text(full_md, encoding="utf-8")
        reports[subj] = {
            "path": str(fp),
            "books": sorted(set(books_used[subj])),
            "words": len(full_md.split()),
            "kb": round(len(full_md.encode("utf-8")) / 1024, 1),
        }
        print(f"  [{subj:9s}] {reports[subj]['words']:6,} words ({reports[subj]['kb']} KB) from {len(reports[subj]['books'])} OpenStax books: {reports[subj]['books'][:4]}", flush=True)
    return reports


def fetch_verified_worked_problems(
    eval_grams: set[tuple[str, ...]], eval_exact: set[str], target_per_subject: int = 120
) -> dict[str, dict[str, Any]]:
    print("\n=== 3) STREAMING VERIFIED UNIVERSITY PROBLEMS (WebInstruct-verified + 13-Gram Dedup!) ===", flush=True)
    cat_map = {
        "physics": "physics",
        "mathematics": "math",
        "math": "math",
        "chemistry": "chemistry",
        "biology": "biology",
    }
    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in ("physics", "math", "chemistry", "biology")}
    dedup_dropped = 0
    seen_ids: set[str] = set()

    ds = load_dataset("TIGER-Lab/WebInstruct-verified", split="train", streaming=True)
    scanned = 0
    for row in ds:
        scanned += 1
        raw_cat = str(row.get("category", "")).lower().strip()
        subj = cat_map.get(raw_cat)
        if not subj or len(buckets[subj]) >= target_per_subject:
            if all(len(buckets[k]) >= target_per_subject for k in buckets) or scanned >= 60_000:
                break
            continue
        diff = str(row.get("difficulty", "")).lower()
        # Prioritize University / Senior High School / Competition rigor!
        if diff and not any(k in diff for k in ("university", "college", "high", "competition", "graduate")):
            continue
        q = str(row.get("question", "")).strip()
        a = str(row.get("answer", "")).strip()
        if not (40 <= len(q) <= 1400 and 1 <= len(a) <= 400):
            continue
        if _is_contaminated(q, eval_grams, eval_exact):
            dedup_dropped += 1
            continue
        rid = str(row.get("id", f"{subj}_{scanned}"))
        if rid in seen_ids:
            continue
        seen_ids.add(rid)
        buckets[subj].append(
            {
                "id": rid,
                "source": "TIGER-Lab/WebInstruct-verified",
                "subject": subj,
                "difficulty": str(row.get("difficulty", "")),
                "answer_type": str(row.get("answer_type", "")),
                "question": q,
                "answer": a,
            }
        )
        if all(len(buckets[k]) >= target_per_subject for k in buckets):
            break

    reports = {}
    for subj, items in buckets.items():
        fp = TRAIN_DIR / f"{subj}_webinstruct.jsonl"
        with open(fp, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        reports[subj] = {"path": str(fp), "count": len(items)}
        print(f"  [{subj:9s}] Saved {len(items)} clean verified university problems -> {fp}", flush=True)
    print(f"  Scanned {scanned:,} WebInstruct-verified rows | 13-gram contamination drops = {dedup_dropped}", flush=True)
    return reports


def fetch_openthoughts_concise_traces(
    eval_grams: set[tuple[str, ...]], eval_exact: set[str], target_per_subject: int = 50
) -> dict[str, dict[str, Any]]:
    print("\n=== 4) STREAMING CONCISE STEP-BY-STEP DERIVATIONS (OpenThoughts3-1.2M Apache-2.0, <=2,600 tok!) ===", flush=True)
    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in ("physics", "math", "chemistry", "biology")}
    dedup_dropped = 0
    ds = load_dataset("open-thoughts/OpenThoughts3-1.2M", split="train", streaming=True)
    scanned = 0
    for row in ds:
        scanned += 1
        dom = str(row.get("domain", "")).lower().strip()
        convs = row.get("conversations") or []
        if len(convs) < 2:
            continue
        q = str(convs[0].get("value", "")).strip()
        resp = str(convs[1].get("value", "")).strip()
        if not (40 <= len(q) <= 1600 and 150 <= len(resp) <= 7500):
            continue
        if "<think>" not in resp or "</think>" not in resp:
            continue
        q_low = q.lower()
        subj = None
        if dom == "math":
            subj = "math"
        elif dom == "science":
            if any(w in q_low for w in ("velocity", "force", "momentum", "electric", "magnetic", "quantum", "photon", "entropy", "kinetic", "torque", "gravity", "capacitor", "wave")):
                subj = "physics"
            elif any(w in q_low for w in ("mole", "molar", "reaction", "ph ", "acid", "alkane", "enthalpy", "oxidation", "orbital", "compound", "titration", "isomer", "equilibrium")):
                subj = "chemistry"
            elif any(w in q_low for w in ("cell", "dna", "rna", "protein", "enzyme", "gene", "mitosis", "neuron", "evolution", "atp", "photosynthesis", "membrane", "species")):
                subj = "biology"
        if not subj or len(buckets[subj]) >= target_per_subject:
            if all(len(buckets[k]) >= target_per_subject for k in buckets) or scanned >= 45_000:
                break
            continue
        if _is_contaminated(q, eval_grams, eval_exact):
            dedup_dropped += 1
            continue
        buckets[subj].append(
            {
                "id": f"ot3_{subj}_{scanned}",
                "source": "open-thoughts/OpenThoughts3-1.2M",
                "subject": subj,
                "question": q,
                "response": resp,
            }
        )
        if all(len(buckets[k]) >= target_per_subject for k in buckets):
            break

    reports = {}
    for subj, items in buckets.items():
        fp = TRAIN_DIR / f"{subj}_openthoughts.jsonl"
        with open(fp, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        reports[subj] = {"path": str(fp), "count": len(items)}
        print(f"  [{subj:9s}] Saved {len(items)} clean concise <think> derivations -> {fp}", flush=True)
    print(f"  Scanned {scanned:,} OpenThoughts3 rows | 13-gram contamination drops = {dedup_dropped}", flush=True)
    return reports


def main() -> None:
    t0 = time.perf_counter()
    eval_sets, eval_grams, eval_exact = fetch_eval_benchmarks()
    tb_rep = fetch_openstax_textbooks()
    wi_rep = fetch_verified_worked_problems(eval_grams, eval_exact, target_per_subject=120)
    ot_rep = fetch_openthoughts_concise_traces(eval_grams, eval_exact, target_per_subject=50)
    manifest = {
        "created_at": time.time(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "zero_benchmaxxing_dedup": "exact + 13-gram substring filter against all 200 held-out eval questions",
        "eval_counts": {k: len(v) for k, v in eval_sets.items()},
        "openstax_textbooks": tb_rep,
        "webinstruct_problems": wi_rep,
        "openthoughts_derivations": ot_rep,
    }
    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== ACADEMIC DATA FACTORY READY ===\n" + json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
