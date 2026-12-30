from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Optional

from .config import LOBES_DIR, StudyConfig
from .daemon import compress_lobes_knots_svd
from .vault import ExactVault, _slugify as slugify


# Canonical 6-division structure for the King James Bible (66 books -> 6 balanced sub-lobes)
KJV_DIVISIONS: list[tuple[str, str, str]] = [
    ("kjv_01_pentateuch", "KJV Shard 1: Pentateuch (Genesis–Deuteronomy)", r"The First Book of Moses: Called Genesis"),
    ("kjv_02_historical", "KJV Shard 2: Historical Books (Joshua–Esther)", r"The Book of Joshua"),
    ("kjv_03_wisdom", "KJV Shard 3: Wisdom & Poetry (Job–Song of Solomon)", r"The Book of Job"),
    ("kjv_04_prophets", "KJV Shard 4: Major & Minor Prophets (Isaiah–Malachi)", r"The Book of the Prophet Isaiah"),
    ("kjv_05_gospels", "KJV Shard 5: Gospels & Acts (Matthew–Acts)", r"The Gospel According to Saint Matthew"),
    ("kjv_06_epistles_rev", "KJV Shard 6: Epistles & Revelation (Romans–Revelation)", r"The Epistle of Paul the Apostle to the Romans"),
]


def strip_gutenberg_wrapper(raw_text: str) -> str:
    """Remove Project Gutenberg header/footer boilerplate while keeping 100% of the book intact."""
    start = re.search(r"\*\*\*\s*START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", raw_text, re.IGNORECASE)
    end = re.search(r"\*\*\*\s*END OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", raw_text, re.IGNORECASE)
    s_idx = start.end() if start else 0
    e_idx = end.start() if end else len(raw_text)
    return raw_text[s_idx:e_idx].strip()


def shard_kjv_bible(raw_text: str) -> list[dict[str, Any]]:
    """Split the full King James Bible cleanly along its 6 canonical literary divisions."""
    body = strip_gutenberg_wrapper(raw_text)
    # Find the body occurrence (skipping the short Gutenberg Table of Contents) of each division anchor
    positions: list[tuple[int, str, str]] = []
    search_from = 0
    for idx_d, (shard_id, title, pat) in enumerate(KJV_DIVISIONS):
        matches = list(re.finditer(pat, body[search_from:], re.IGNORECASE))
        if not matches:
            continue
        # For Genesis (idx 0), take the 2nd occurrence if a TOC listing precedes it; else 1st after previous shard
        chosen = matches[1] if (idx_d == 0 and len(matches) >= 2 and matches[0].start() < 3000) else matches[0]
        abs_pos = search_from + chosen.start()
        positions.append((abs_pos, shard_id, title))
        search_from = abs_pos + 100

    if len(positions) < 2:
        return shard_massive_text(body, base_id="kjv", title="King James Bible", target_shards=6)

    shards = []
    for idx, (pos, sid, title) in enumerate(positions):
        nxt = positions[idx + 1][0] if idx + 1 < len(positions) else len(body)
        chunk = body[pos:nxt].strip()
        shards.append(
            {
                "shard_id": sid,
                "title": title,
                "word_count": len(chunk.split()),
                "char_count": len(chunk),
                "text": chunk,
            }
        )
    return shards


def shard_massive_text(
    raw_text: str,
    *,
    base_id: str,
    title: str,
    target_shards: int = 6,
) -> list[dict[str, Any]]:
    """
    Universal semantic sub-lobe sharder for massive books & multi-volume canons:
    Splits on Volume / Book / Part / Chapter boundaries into `target_shards` balanced sub-lobes.
    """
    text = raw_text.strip()
    # First check for explicit `# VOLUME` / `## VOLUME` / `VOLUME I` headings
    vol_splits = list(re.finditer(r"(?m)^(?:#{1,2}\s+)?(VOLUME\s+[IVX\d]+[^\n]*)$", text))
    if len(vol_splits) >= 2:
        shards = []
        for i, m in enumerate(vol_splits):
            start = m.start()
            end = vol_splits[i + 1].start() if i + 1 < len(vol_splits) else len(text)
            chunk = text[start:end].strip()
            vtitle = m.group(1).strip()
            sid = slugify(f"{base_id}_vol{i+1}")
            shards.append(
                {
                    "shard_id": sid,
                    "title": f"{title} — {vtitle}",
                    "word_count": len(chunk.split()),
                    "char_count": len(chunk),
                    "text": chunk,
                }
            )
        return shards

    # Fallback: group paragraphs cleanly into `target_shards` balanced shards
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    per = max(1, (len(paras) + target_shards - 1) // target_shards)
    shards = []
    for i in range(0, len(paras), per):
        chunk = "\n\n".join(paras[i : i + per])
        s_idx = len(shards) + 1
        shards.append(
            {
                "shard_id": slugify(f"{base_id}_shard{s_idx:02d}"),
                "title": f"{title} — Shard {s_idx}",
                "word_count": len(chunk.split()),
                "char_count": len(chunk),
                "text": chunk,
            }
        )
    return shards


def ingest_sharded_massive_book(
    vault: ExactVault,
    *,
    title: str,
    raw_text: str,
    base_id: str,
    domain: str = "knowledge_engineering",
    is_kjv: bool = False,
    target_shards: int = 6,
    embed_shards: bool = True,
) -> dict[str, Any]:
    """
    Bible-Scale Lossless Ingestion:
    1. Splits massive book into `N` semantic shards.
    2. Indexes EVERY shard losslessly into ExactVault (Zstd + FTS5 + int8 vectors + HippoRAG 2 Entity Graph).
    3. Verifies 100% lossless byte reconstruction & discovers cross-shard HippoRAG 2 Multi-Hop bridges!
    """
    t0 = time.perf_counter()
    shards = shard_kjv_bible(raw_text) if is_kjv else shard_massive_text(
        raw_text, base_id=base_id, title=title, target_shards=target_shards
    )
    shard_reports = []
    shard_ids = []
    total_raw_kb = 0.0
    total_zstd_kb = 0.0
    total_passages = 0
    total_words = 0

    for sh in shards:
        info = vault.ingest_book(
            title=sh["title"],
            raw_text=sh["text"],
            source_name=f"{sh['shard_id']}.txt",
            book_id=sh["shard_id"],
        )
        vault.set_book_domain(sh["shard_id"], domain)
        # Verify 100% byte-for-byte lossless reconstruction!
        roundtrip_ok = (vault.get_raw_text(sh["shard_id"]) == sh["text"])
        shard_ids.append(sh["shard_id"])
        total_raw_kb += info["raw_kb"]
        total_zstd_kb += info["compressed_kb"]
        total_passages += info["passage_count"]
        total_words += info["word_count"]
        shard_reports.append(
            {
                "shard_id": sh["shard_id"],
                "title": sh["title"],
                "words": info["word_count"],
                "chapters": info["chapter_count"],
                "passages": info["passage_count"],
                "raw_kb": info["raw_kb"],
                "zstd_kb": info["compressed_kb"],
                "compression_ratio": info["compression_ratio"],
                "ingest_ms": info["ingest_ms"],
                "lossless_exact": roundtrip_ok,
            }
        )

    cross_bridges = vault.find_cross_book_multihop_chains(shard_ids, limit=20)
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "title": title,
        "base_id": base_id,
        "shard_count": len(shard_ids),
        "shard_ids": shard_ids,
        "total_words": total_words,
        "total_passages": total_passages,
        "total_raw_kb": round(total_raw_kb, 1),
        "total_zstd_kb": round(total_zstd_kb, 1),
        "compression_ratio": round(total_raw_kb / max(total_zstd_kb, 0.1), 2),
        "all_lossless": all(r["lossless_exact"] for r in shard_reports),
        "cross_shard_bridges_found": len(cross_bridges),
        "cross_shard_bridges_sample": cross_bridges[:8],
        "elapsed_s": elapsed_s,
        "shards": shard_reports,
    }


def compress_book_shards_knots(
    shard_ids: list[str],
    master_lobe_id: str,
    target_rank: int = 16,
    merge_mode: str = "sum",
) -> dict[str, Any]:
    """Compress N trained book sub-lobe shards into ONE compact KnOTS SVD master lobe!"""
    return compress_lobes_knots_svd(
        lobe_ids=shard_ids,
        output_lobe_id=master_lobe_id,
        target_rank=target_rank,
        merge_mode=merge_mode,
    )
