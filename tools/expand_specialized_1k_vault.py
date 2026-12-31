#!/usr/bin/env python3
"""
Living Mind V4 — Specialized 1,000+ Technical & Academic Book Vault Expander (CPU-Only)

Streams authoritative, non-gated open textbooks, USMLE medical texts, MIT OCW courses,
peer-reviewed STEM monographs (DOAB), LibreTexts, Pressbooks, and core systems manuals
(Python PEPs, Rust Book, Linux Man Pages) straight into a 100% lossless Zstd SQLite Vault
without storing raw Parquet caches on SSD.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import sqlite3
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterator

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_url

from living_mind.config import DATA_DIR, ensure_dirs
from living_mind.vault import ExactVault

ensure_dirs()


def _stream_hf_jsonl_gz(repo_id: str, max_files: int = 3) -> Iterator[dict[str, Any]]:
    """
    Stream gzipped JSONL shards directly over HTTPS with Python's stdlib gzip+json
    (bypasses PyArrow's 1 MB JSON parser buffer limit with zero SSD temp cache!).
    """
    api = HfApi()
    files = sorted(f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".json.gz") or f.endswith(".jsonl.gz"))
    for fname in files[:max_files]:
        url = hf_hub_url(repo_id=repo_id, filename=fname, repo_type="dataset")
        req = urllib.request.Request(url, headers={"User-Agent": "living-mind-vault/0.4"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            with gzip.GzipFile(fileobj=resp) as gz:
                for raw_line in gz:
                    if not raw_line:
                        continue
                    try:
                        yield json.loads(raw_line.decode("utf-8", errors="replace"))
                    except Exception:
                        continue

SPEC_KEYWORDS = (
    "computer", "algorithm", "math", "calculus", "algebra", "statistic", "probab",
    "physics", "quantum", "mechanic", "thermo", "electr", "circuit", "signal",
    "engineer", "chem", "organic", "biochem", "biolog", "genet", "anatom", "physiol",
    "medic", "clinic", "pathol", "pharmac", "neuro", "econom", "financ", "account",
    "law", "legal", "constitu", "system", "network", "security", "crypto", "database",
    "machine learning", "data science", "software", "operating", "compiler", "robot",
)


def _clean_title(raw: str, fallback: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9\s:&,'()./-]+", " ", str(raw or "")).strip()
    s = re.sub(r"\s+", " ", s)[:96].strip()
    return s if len(s) >= 4 else fallback


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:48]


def _is_specialized(text: str) -> bool:
    low = (text or "").lower()
    return any(k in low for k in SPEC_KEYWORDS)


def _existing_keys(db_path: Path) -> tuple[set[str], set[str]]:
    if not db_path.exists():
        return set(), set()
    with sqlite3.connect(str(db_path)) as c:
        rows = c.execute("SELECT book_id, title FROM books").fetchall()
    return {r[0] for r in rows}, {r[1].lower() for r in rows}


def expand_specialized_vault(
    *,
    db_path: Path,
    libre_target: int = 240,
    press_target: int = 100,
    doab_target: int = 100,
    mit_target: int = 50,
) -> dict[str, Any]:
    vault = ExactVault(db_path=db_path)
    existing_ids, existing_titles = _existing_keys(db_path)
    t0 = time.perf_counter()
    added: dict[str, int] = {
        "openstax": 0,
        "medrag": 0,
        "mit_ocw": 0,
        "libretexts": 0,
        "pressbooks": 0,
        "doab": 0,
        "manuals": 0,
    }
    words_added = 0

    def _ingest(bid: str, title: str, text: str, domain: str, bucket: str) -> bool:
        nonlocal words_added
        if bid in existing_ids or title.lower() in existing_titles:
            return False
        if len(text.split()) < 350:
            return False
        info = vault.ingest_book(title=title, raw_text=text, source_name=f"{bid}.md", book_id=bid)
        vault.set_book_domain(bid, domain)
        existing_ids.add(bid)
        existing_titles.add(title.lower())
        added[bucket] += 1
        words_added += info["word_count"]
        return True

    # ── 1. HuggingFaceTB/openstax_paragraphs (~70 full English OpenStax textbooks) ──
    print("[1/7] Streaming HuggingFaceTB/openstax_paragraphs...", flush=True)
    try:
        ds = load_dataset("HuggingFaceTB/openstax_paragraphs", split="train", streaming=True)
        for idx, row in enumerate(ds, 1):
            if str(row.get("language") or "en").lower() not in ("en", "english", ""):
                continue
            title = _clean_title(row.get("book_title") or row.get("title"), f"OpenStax Volume {idx}")
            parts: list[str] = []
            chapters = row.get("chapters") or []
            if isinstance(chapters, list):
                for ch in chapters:
                    if not isinstance(ch, dict):
                        continue
                    ct = ch.get("title") or ch.get("chapter_title") or ""
                    if ct:
                        parts.append(f"# {ct}")
                    for sec in (ch.get("sections") or []):
                        if isinstance(sec, dict):
                            st = sec.get("title") or ""
                            if st:
                                parts.append(f"## {st}")
                            for p in (sec.get("paragraphs") or sec.get("paragraph") or []):
                                if isinstance(p, str) and p.strip():
                                    parts.append(p.strip())
                                elif isinstance(p, dict) and p.get("text"):
                                    parts.append(str(p["text"]).strip())
            if not parts and row.get("text"):
                parts = [str(row["text"])]
            full_text = "\n\n".join(parts)[:60000]
            _ingest(f"spec_openstax_{_slug(title)}_{idx:02d}", f"OpenStax: {title}", full_text, "specialized_textbooks", "openstax")
        print(f"  [OpenStax] +{added['openstax']} books ({time.perf_counter()-t0:.1f}s)", flush=True)
    except Exception as e:
        print(f"  [OpenStax] Warn: {e}", flush=True)

    # ── 2. MedRAG/textbooks (18 canonical USMLE medical textbooks) ──
    print("[2/7] Streaming MedRAG/textbooks (USMLE medical canon)...", flush=True)
    try:
        ds = load_dataset("MedRAG/textbooks", split="train", streaming=True)
        med_books: dict[str, list[str]] = {}
        for row in ds:
            t = str(row.get("title") or "Medical_Text").strip()
            c = str(row.get("content") or row.get("contents") or row.get("text") or "").strip()
            if not c:
                continue
            med_books.setdefault(t, [])
            if len(med_books[t]) < 120:  # ~18k–25k high-density clinical words per canon volume
                med_books[t].append(c)
        for t, chunks in sorted(med_books.items()):
            clean = _clean_title(t.replace("_", " "), t)
            full_text = "\n\n".join(chunks)[:75000]
            _ingest(f"spec_medrag_{_slug(t)}", f"Medical Canon: {clean}", full_text, "specialized_medicine", "medrag")
        print(f"  [MedRAG] +{added['medrag']} medical textbooks ({time.perf_counter()-t0:.1f}s)", flush=True)
    except Exception as e:
        print(f"  [MedRAG] Warn: {e}", flush=True)

    # ── 3. jablonkagroup/mit-ocw-lecture-transcripts (50 MIT OCW courses) ──
    print(f"[3/7] Streaming jablonkagroup/mit-ocw-lecture-transcripts (up to {mit_target} courses)...", flush=True)
    try:
        ds = load_dataset("jablonkagroup/mit-ocw-lecture-transcripts", split="train", streaming=True)
        courses: dict[str, list[str]] = {}
        topics: dict[str, str] = {}
        for row in ds:
            course = str(row.get("course") or row.get("course_name") or "").strip()
            txt = str(row.get("text") or row.get("transcript") or "").strip()
            if not course or len(txt) < 300:
                continue
            if course not in courses and len(courses) >= mit_target:
                continue
            courses.setdefault(course, [])
            if len(courses[course]) < 12:
                courses[course].append(txt[:4500])
                if course not in topics and row.get("topic"):
                    topics[course] = str(row["topic"])
        for i, (course, chunks) in enumerate(sorted(courses.items()), 1):
            clean = _clean_title(course.replace("-", " ").title(), f"MIT Course {i}")
            full_text = "\n\n---\n\n".join(chunks)[:55000]
            _ingest(f"spec_mitocw_{i:03d}_{_slug(course)[:24]}", f"MIT OCW: {clean}", full_text, "specialized_mit_ocw", "mit_ocw")
        print(f"  [MIT OCW] +{added['mit_ocw']} MIT courses ({time.perf_counter()-t0:.1f}s)", flush=True)
    except Exception as e:
        print(f"  [MIT OCW] Warn: {e}", flush=True)

    # ── 4. common-pile/libretexts_filtered (+240 STEM/Med/Eng/Stats books) ──
    print(f"[4/7] Streaming common-pile/libretexts_filtered (+{libre_target} specialized STEM books)...", flush=True)
    try:
        ds = _stream_hf_jsonl_gz("common-pile/libretexts_filtered", max_files=3)
        grouped: dict[str, list[str]] = {}
        titles: dict[str, str] = {}
        scanned = 0
        for row in ds:
            scanned += 1
            txt = str(row.get("text") or "").strip()
            if len(txt) < 400:
                continue
            meta = row.get("metadata") or {}
            src = str(meta.get("book_url") or meta.get("url") or row.get("id") or f"lt_{scanned}")
            parts = [p for p in src.replace("https://", "").replace("http://", "").split("/") if p]
            bk = "/".join(parts[:4]) if len(parts) >= 4 else parts[0]
            cand_title = _clean_title(parts[3].replace("_", " ") if len(parts) >= 4 else bk, f"LibreTexts STEM {len(grouped)+1}")
            if f"libretexts: {cand_title}".lower() in existing_titles or f"stem libretexts: {cand_title}".lower() in existing_titles:
                continue
            if bk not in grouped and len(grouped) >= libre_target:
                if all(len(v) >= 4 for v in grouped.values()):
                    break
                continue
            grouped.setdefault(bk, [])
            if len(grouped[bk]) < 10:
                grouped[bk].append(txt[:5000])
                titles.setdefault(bk, cand_title)
            if scanned >= 28000:
                break
        for i, (bk, chunks) in enumerate(grouped.items(), 1):
            full_text = "\n\n---\n\n".join(chunks)[:50000]
            _ingest(f"spec_libre_{i:03d}_{_slug(titles[bk])[:24]}", f"STEM LibreTexts: {titles[bk]}", full_text, "specialized_stem", "libretexts")
        print(f"  [LibreTexts Filtered] +{added['libretexts']} books ({time.perf_counter()-t0:.1f}s)", flush=True)
    except Exception as e:
        print(f"  [LibreTexts Filtered] Warn: {e}", flush=True)

    # ── 5. common-pile/pressbooks_filtered (+100 CS/Eng/Med/Math/Finance/Law books) ──
    print(f"[5/7] Streaming common-pile/pressbooks_filtered (+{press_target} specialized OER books)...", flush=True)
    try:
        ds = _stream_hf_jsonl_gz("common-pile/pressbooks_filtered", max_files=3)
        grouped_pb: dict[str, list[str]] = {}
        pb_titles: dict[str, str] = {}
        scanned = 0
        for row in ds:
            scanned += 1
            meta = row.get("metadata") or {}
            subj = str(meta.get("subject") or "")
            raw_t = str(meta.get("title") or meta.get("book_title") or "")
            if not _is_specialized(f"{subj} {raw_t}"):
                continue
            txt = str(row.get("text") or "").strip()
            if len(txt) < 400:
                continue
            bk = str(meta.get("book_url") or raw_t or f"pb_{scanned}")
            if bk not in grouped_pb and len(grouped_pb) >= press_target:
                if all(len(v) >= 4 for v in grouped_pb.values()):
                    break
                continue
            grouped_pb.setdefault(bk, [])
            if len(grouped_pb[bk]) < 8:
                grouped_pb[bk].append(txt[:5500])
                pb_titles.setdefault(bk, _clean_title(raw_t, f"Specialized OER {len(pb_titles)+1}"))
            if scanned >= 22000:
                break
        for i, (bk, chunks) in enumerate(grouped_pb.items(), 1):
            full_text = "\n\n---\n\n".join(chunks)[:45000]
            _ingest(f"spec_press_{i:03d}_{_slug(pb_titles[bk])[:24]}", f"University OER: {pb_titles[bk]}", full_text, "specialized_oer", "pressbooks")
        print(f"  [Pressbooks Filtered] +{added['pressbooks']} books ({time.perf_counter()-t0:.1f}s)", flush=True)
    except Exception as e:
        print(f"  [Pressbooks Filtered] Warn: {e}", flush=True)

    # ── 6. common-pile/doab_filtered (+100 peer-reviewed STEM/CS/Econ/Med monographs) ──
    print(f"[6/7] Streaming common-pile/doab_filtered (+{doab_target} peer-reviewed monographs)...", flush=True)
    try:
        ds = _stream_hf_jsonl_gz("common-pile/doab_filtered", max_files=2)
        scanned = 0
        for row in ds:
            scanned += 1
            txt = str(row.get("text") or "").strip()
            if len(txt.split()) < 700:
                continue
            meta = row.get("metadata") or {}
            first_hdr = next((ln.lstrip("#").strip() for ln in txt.splitlines()[:10] if 6 <= len(ln.strip()) <= 95), "")
            raw_t = str(meta.get("title") or first_hdr or "")
            if not _is_specialized(f"{raw_t} {txt[:600]}"):
                continue
            title = _clean_title(raw_t, f"DOAB Monograph #{added['doab']+1}")
            bid = f"spec_doab_{added['doab']+1:03d}_{_slug(title)[:24]}"
            _ingest(bid, f"Monograph: {title}", txt[:45000], "specialized_monographs", "doab")
            if added["doab"] >= doab_target or scanned >= 12000:
                break
        print(f"  [DOAB Monographs] +{added['doab']} monographs ({time.perf_counter()-t0:.1f}s)", flush=True)
    except Exception as e:
        print(f"  [DOAB Monographs] Warn: {e}", flush=True)

    # ── 7. Core Systems & Engineering Manuals (Python PEPs, Linux Man Pages, Rust Book) ──
    print("[7/7] Ingesting Python PEPs, Linux Man Pages, and The Rust Book...", flush=True)
    try:
        ds = load_dataset("common-pile/python_enhancement_proposals_filtered", split="train", streaming=True)
        pep_chunks: list[str] = []
        vol = 1
        for row in ds:
            txt = str(row.get("text") or "").strip()
            if len(txt) < 300:
                continue
            pep_chunks.append(txt[:4000])
            if len(pep_chunks) >= 25:
                _ingest(f"spec_python_peps_vol{vol:02d}", f"Python Enhancement Proposals (Vol. {vol})", "\n\n---\n\n".join(pep_chunks), "specialized_systems", "manuals")
                pep_chunks = []
                vol += 1
        if pep_chunks:
            _ingest(f"spec_python_peps_vol{vol:02d}", f"Python Enhancement Proposals (Vol. {vol})", "\n\n---\n\n".join(pep_chunks), "specialized_systems", "manuals")
    except Exception as e:
        print(f"  [Python PEPs] Warn: {e}", flush=True)

    try:
        ds = load_dataset("tmskss/linux-man-pages-tldr-summarized", split="train", streaming=True)
        man_chunks: list[str] = []
        vol = 1
        for row in ds:
            name = str(row.get("Command Name") or row.get("command") or "").strip()
            summ = str(row.get("Summary") or row.get("text") or row.get("description") or "").strip()
            if not summ:
                continue
            man_chunks.append(f"## {name}\n{summ}")
            if len(man_chunks) >= 40:
                _ingest(f"spec_linux_man_vol{vol:02d}", f"Linux Systems Manual (Vol. {vol})", "\n\n".join(man_chunks), "specialized_systems", "manuals")
                man_chunks = []
                vol += 1
        if man_chunks:
            _ingest(f"spec_linux_man_vol{vol:02d}", f"Linux Systems Manual (Vol. {vol})", "\n\n".join(man_chunks), "specialized_systems", "manuals")
    except Exception as e:
        print(f"  [Linux Man] Warn: {e}", flush=True)

    try:
        with urllib.request.urlopen("https://github.com/rust-lang/book/archive/refs/heads/main.zip", timeout=30) as resp:
            zbytes = resp.read()
        with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
            md_files = sorted(n for n in zf.namelist() if "/src/ch" in n and n.endswith(".md"))
            chap_groups: dict[str, list[str]] = {}
            for name in md_files:
                m = re.search(r"(ch\d\d)", name)
                key = m.group(1) if m else "misc"
                chap_groups.setdefault(key, []).append(zf.read(name).decode("utf-8", errors="replace"))
            for key, texts in sorted(chap_groups.items()):
                _ingest(f"spec_rust_book_{key}", f"The Rust Programming Language ({key.upper()})", "\n\n".join(texts)[:45000], "specialized_systems", "manuals")
    except Exception as e:
        print(f"  [Rust Book] Warn: {e}", flush=True)

    with sqlite3.connect(str(db_path)) as c:
        tot_books, tot_words = c.execute("SELECT COUNT(*), COALESCE(SUM(word_count),0) FROM books").fetchone()
        tot_pass = c.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
    db_mb = round(db_path.stat().st_size / (1024 * 1024), 2)
    elapsed = round(time.perf_counter() - t0, 1)

    summary = {
        "added_by_source": added,
        "added_total_books": sum(added.values()),
        "added_words": words_added,
        "world_vault_total_books": tot_books,
        "world_vault_total_words": tot_words,
        "world_vault_total_passages": tot_pass,
        "db_size_mb": db_mb,
        "elapsed_s": elapsed,
    }
    print(f"\n[SPECIALIZED 1K VAULT COMPLETE] {summary}", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=str, default=str(DATA_DIR / "world_vault.db"))
    p.add_argument("--libre", type=int, default=240)
    p.add_argument("--press", type=int, default=100)
    p.add_argument("--doab", type=int, default=100)
    p.add_argument("--mit", type=int, default=50)
    args = p.parse_args()
    expand_specialized_vault(
        db_path=Path(args.db),
        libre_target=args.libre,
        press_target=args.press,
        doab_target=args.doab,
        mit_target=args.mit,
    )
