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


def load_existing_eval_shield() -> tuple[dict[str, int], set[tuple[str, ...]], set[str]]:
    all_q = []
    counts = {}
    for subj, fname in [
        ("physics", "mmlu_pro_physics_50.json"),
        ("chemistry", "mmlu_pro_chemistry_50.json"),
        ("biology", "mmlu_pro_biology_50.json"),
        ("math", "math_500_50.json"),
    ]:
        items = json.loads((EVAL_DIR / fname).read_text(encoding="utf-8"))
        counts[subj] = len(items)
        all_q.extend(x["question"] for x in items)
    return counts, _build_13grams(all_q), {" ".join(_norm_words(t)) for t in all_q}


def fetch_full_openstax_textbooks() -> dict[str, dict[str, Any]]:
    print("=== 1) STREAMING FULL OPENSTAX COLLEGE TEXTBOOK CHAPTERS (CC-BY 4.0) ===", flush=True)
    subj_rules = {
        "physics": ("university physics", "college physics"),
        "math": ("calculus volume", "college algebra", "precalculus", "introductory statistics"),
        "chemistry": ("chemistry 2e", "organic chemistry", "chemistry: atoms first"),
        "biology": ("biology 2e", "anatomy and physiology", "microbiology"),
    }
    buckets: dict[str, list[str]] = {k: [] for k in subj_rules}
    books_used: dict[str, list[str]] = {k: [] for k in subj_rules}
    char_caps = {k: 160_000 for k in subj_rules}  # ~26,000 dense words per subject!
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

        ch_list = row.get("chapters") or []
        parts = [f"# {title}\n"]
        for ch in ch_list:
            if not isinstance(ch, dict):
                continue
            ctitle = str(ch.get("title") or "").strip()
            if not ctitle or any(sk in ctitle.lower() for sk in ("preface", "index", "appendix", "answer key")):
                continue
            # Recursively harvest ALL non-empty text strings inside sections/subsections!
            sec_buf = []
            for sec in (ch.get("sections") or []):
                if not isinstance(sec, dict):
                    continue
                stitle = str(sec.get("title") or "").strip()
                # Check paragraph, paragraphs, text, or subsections!
                p_texts = []
                if isinstance(sec.get("paragraph"), str) and len(sec["paragraph"].strip()) > 60:
                    p_texts.append(sec["paragraph"].strip())
                for k_sub in ("paragraphs", "text", "content"):
                    val = sec.get(k_sub)
                    if isinstance(val, str) and len(val.strip()) > 60:
                        p_texts.append(val.strip())
                    elif isinstance(val, list):
                        for item in val:
                            if isinstance(item, str) and len(item.strip()) > 60:
                                p_texts.append(item.strip())
                            elif isinstance(item, dict):
                                for sv in item.values():
                                    if isinstance(sv, str) and len(sv.strip()) > 60:
                                        p_texts.append(sv.strip())
                for sub in (sec.get("subsections") or []):
                    if isinstance(sub, dict):
                        for sv in sub.values():
                            if isinstance(sv, str) and len(sv.strip()) > 60:
                                p_texts.append(sv.strip())
                if p_texts:
                    sec_buf.append(f"### {stitle or ctitle}\n" + "\n\n".join(p_texts[:4]) + "\n")
                if sum(len(x) for x in sec_buf) > 5500:
                    break
            if sec_buf:
                parts.append(f"## {ctitle}\n" + "\n".join(sec_buf))
                if sum(len(x) for x in parts) + cur_chars[matched_subj] >= char_caps[matched_subj]:
                    break
        if len(parts) > 1:
            joined = "\n".join(parts)
            buckets[matched_subj].append(joined)
            books_used[matched_subj].append(title)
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
        print(f"  [{subj:9s}] {reports[subj]['words']:6,} words ({reports[subj]['kb']} KB) from {reports[subj]['books']}", flush=True)
    return reports


def fetch_megascience_derivations(
    eval_grams: set[tuple[str, ...]], eval_exact: set[str], target_per_subject: int = 100
) -> dict[str, dict[str, Any]]:
    print("\n=== 2) STREAMING UNIVERSITY TEXTBOOK WORKED DERIVATIONS (MegaScience/TextbookReasoning + 13-Gram Dedup!) ===", flush=True)
    subj_map = {
        "physics": "physics",
        "math": "math",
        "mathematics": "math",
        "chemistry": "chemistry",
        "biology": "biology",
    }
    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in ("physics", "math", "chemistry", "biology")}
    dedup_dropped = 0
    scanned = 0
    ds = load_dataset("MegaScience/TextbookReasoning", split="train", streaming=True)
    for row in ds:
        scanned += 1
        raw_s = str(row.get("subject", "")).lower().strip()
        subj = subj_map.get(raw_s)
        if not subj or len(buckets[subj]) >= target_per_subject:
            if all(len(buckets[k]) >= target_per_subject for k in buckets) or scanned >= 120_000:
                break
            continue
        q = str(row.get("question", "")).strip()
        ans = str(row.get("answer", "")).strip()
        ref = str(row.get("reference_answer", "")).strip()
        if not (45 <= len(q) <= 1400 and 120 <= len(ans) <= 2800):
            continue
        if _is_contaminated(q, eval_grams, eval_exact):
            dedup_dropped += 1
            continue
        # Wrap clean derivation into concise <think> + boxed reference answer format!
        resp = f"<think>\n{ans}\n</think>\nFinal Answer: \\boxed{{{ref or ans.splitlines()[-1][:80]}}}"
        buckets[subj].append(
            {
                "id": f"ms_{subj}_{scanned}",
                "source": "MegaScience/TextbookReasoning",
                "subject": subj,
                "question": q,
                "reference_answer": ref,
                "response": resp,
            }
        )
        if all(len(buckets[k]) >= target_per_subject for k in buckets):
            break

    reports = {}
    for subj, items in buckets.items():
        fp = TRAIN_DIR / f"{subj}_derivations.jsonl"
        with open(fp, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        reports[subj] = {"path": str(fp), "count": len(items)}
        print(f"  [{subj:9s}] Saved {len(items)} clean worked textbook derivations -> {fp}", flush=True)
    print(f"  Scanned {scanned:,} MegaScience rows | 13-gram contamination drops = {dedup_dropped}", flush=True)
    return reports


def main() -> None:
    t0 = time.perf_counter()
    eval_counts, eval_grams, eval_exact = load_existing_eval_shield()
    tb_rep = fetch_full_openstax_textbooks()
    ms_rep = fetch_megascience_derivations(eval_grams, eval_exact, target_per_subject=100)
    manifest = json.loads((OUT_ROOT / "manifest.json").read_text()) if (OUT_ROOT / "manifest.json").exists() else {}
    manifest.update(
        {
            "updated_at": time.time(),
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "eval_counts": eval_counts,
            "openstax_textbooks": tb_rep,
            "megascience_derivations": ms_rep,
        }
    )
    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== ENRICHED ACADEMIC DATA FACTORY ===\n" + json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
