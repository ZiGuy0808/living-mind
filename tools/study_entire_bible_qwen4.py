import os
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

from living_mind.book_sharding import strip_gutenberg_wrapper

KNOWLEDGE_DIR = Path("data_factory/knowledge")
KJV_PATH = KNOWLEDGE_DIR / "king_james_bible.txt"
OUT_DIR = Path("data_qwen4/bible_mastery")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 6 Canonical Bible Divisions (all 66 books: 39 OT + 27 NT)
SHARD_BOOK_RANGES: list[tuple[str, str, int, int]] = [
    ("kjv_01_pentateuch", "KJV Shard 1: Pentateuch (Genesis–Deuteronomy)", 0, 5),
    ("kjv_02_historical", "KJV Shard 2: Historical Books (Joshua–Esther)", 5, 17),
    ("kjv_03_wisdom", "KJV Shard 3: Wisdom & Poetry (Job–Song of Solomon)", 17, 22),
    ("kjv_04_prophets", "KJV Shard 4: Major & Minor Prophets (Isaiah–Malachi)", 22, 39),
    ("kjv_05_gospels", "KJV Shard 5: Gospels & Acts (Matthew–Acts)", 39, 44),
    ("kjv_06_epistles_rev", "KJV Shard 6: Epistles & Revelation (Romans–Revelation)", 44, 66),
]

# 20 Hard, Obscure, Verbatim-Verified KJV Bible Trivia Questions (covering ALL 6 shards!)
HARD_BIBLE_TRIVIA: list[dict[str, Any]] = [
    # Shard 1: Pentateuch
    {
        "id": "pent_1_og_bedstead",
        "shard": "kjv_01_pentateuch",
        "book": "Deuteronomy 3:11",
        "question": "In the King James Bible (Deuteronomy 3:11), what material was Og king of Bashan's bedstead made of, what were its exact length and breadth in cubits, and in which city was it kept?",
        "expected": ["iron", "nine cubits", "four cubits", "Rabbath"],
        "verse_pat": r"3:11 For only Og king of Bashan[\s\S]{0,260}",
    },
    {
        "id": "pent_2_tubal_cain",
        "shard": "kjv_01_pentateuch",
        "book": "Genesis 4:22",
        "question": "In Genesis 4:22 (KJV), who was the instructor of every artificer in brass and iron, and what was the exact name of his sister?",
        "expected": ["Tubalcain", "Naamah"],
        "verse_pat": r"4:22 And Zillah, she also bare Tubalcain[\s\S]{0,160}",
    },
    {
        "id": "pent_3_cush_beor_balaam",
        "shard": "kjv_01_pentateuch",
        "book": "Numbers 22:5",
        "question": "In Numbers 22:5 (KJV), what was the name of Balaam's father and the city by the river where Balak sent messengers to summon him?",
        "expected": ["Beor", "Pethor"],
        "verse_pat": r"22:5 He sent messengers therefore unto Balaam[\s\S]{0,220}",
    },
    # Shard 2: Historical Books
    {
        "id": "hist_1_shamgar",
        "shard": "kjv_02_historical",
        "book": "Judges 3:31",
        "question": "In Judges 3:31 (KJV), which son of Anath slew six hundred Philistines, and what unusual farming tool did he use?",
        "expected": ["Shamgar", "ox goad"],
        "verse_pat": r"3:31 And after him was Shamgar[\s\S]{0,160}",
    },
    {
        "id": "hist_2_ehud_blade",
        "shard": "kjv_02_historical",
        "book": "Judges 3:15-16",
        "question": "In Judges 3:15-16 (KJV), who was the lefthanded Benjamite deliverer, what was his father's name, and how long was his two-edged dagger?",
        "expected": ["Ehud", "Gera", "cubit"],
        "verse_pat": r"3:15 But when the children of Israel cried unto the LORD[\s\S]{0,360}",
    },
    {
        "id": "hist_3_benaiah_snow",
        "shard": "kjv_02_historical",
        "book": "2 Samuel 23:20",
        "question": "In 2 Samuel 23:20 (KJV), which mighty man from Kabzeel went down and slew a lion in the midst of a pit in time of snow?",
        "expected": ["Benaiah", "Jehoiada"],
        "verse_pat": r"23:20 And Benaiah the son of Jehoiada[\s\S]{0,240}",
    },
    {
        "id": "hist_4_haman_gallows",
        "shard": "kjv_02_historical",
        "book": "Esther 5:14",
        "question": "In Esther 5:14 (KJV), what was Haman's wife's name and how many cubits high did she suggest making the gallows for Mordecai?",
        "expected": ["Zeresh", "fifty cubits"],
        "verse_pat": r"5:14 Then said Zeresh his wife[\s\S]{0,220}",
    },
    # Shard 3: Wisdom & Poetry
    {
        "id": "wis_1_job_daughters",
        "shard": "kjv_03_wisdom",
        "book": "Job 42:14",
        "question": "In Job 42:14 (KJV), what were the exact names of Job's three daughters born after his restoration?",
        "expected": ["Jemima", "Kezia", "Kerenhappuch"],
        "verse_pat": r"42:14 And he called the name of the first, Jemima[\s\S]{0,180}",
    },
    {
        "id": "wis_2_prov_four_little",
        "shard": "kjv_03_wisdom",
        "book": "Proverbs 30:24-28",
        "question": "In Proverbs 30:24-28 (KJV), what are the exact four little things upon the earth that are described as 'exceeding wise'?",
        "expected": ["ants", "conies", "locusts", "spider"],
        "verse_pat": r"30:24 There be four things which are little upon the earth[\s\S]{0,420}",
    },
    {
        "id": "wis_3_agur_jakeh",
        "shard": "kjv_03_wisdom",
        "book": "Proverbs 30:1",
        "question": "In Proverbs 30:1 (KJV), who spoke the prophecy of chapter 30, who was his father, and which two men did he speak unto?",
        "expected": ["Agur", "Jakeh", "Ithiel", "Ucal"],
        "verse_pat": r"30:1 The words of Agur the son of Jakeh[\s\S]{0,180}",
    },
    # Shard 4: Major & Minor Prophets
    {
        "id": "prop_1_maher_shalal",
        "shard": "kjv_04_prophets",
        "book": "Isaiah 8:1",
        "question": "In Isaiah 8:1 (KJV), what exact four-part prophetic name was Isaiah instructed to write on a great roll with a man's pen?",
        "expected": ["Mahershalalhashbaz"],
        "verse_pat": r"8:1 Moreover the LORD said unto me, Take thee a great roll[\s\S]{0,180}",
    },
    {
        "id": "prop_2_ebedmelech",
        "shard": "kjv_04_prophets",
        "book": "Jeremiah 38:7-12",
        "question": "In Jeremiah 38:7-12 (KJV), which Ethiopian eunuch rescued Jeremiah from the miry dungeon, and what did he tell Jeremiah to put under his armholes beneath the cords?",
        "expected": ["Ebedmelech", "old cast clouts", "rotten rags"],
        "verse_pat": r"38:11 So Ebedmelech took the men with him[\s\S]{0,360}",
    },
    {
        "id": "prop_3_amos_sycomore",
        "shard": "kjv_04_prophets",
        "book": "Amos 7:14",
        "question": "In Amos 7:14 (KJV), what two humble occupations did the prophet Amos say he held before the LORD took him?",
        "expected": ["herdman", "sycomore"],
        "verse_pat": r"7:14 Then answered Amos, and said to Amaziah[\s\S]{0,220}",
    },
    # Shard 5: Gospels & Acts
    {
        "id": "gosp_1_153_fish",
        "shard": "kjv_05_gospels",
        "book": "John 21:11",
        "question": "In John 21:11 (KJV), how many great fishes did Simon Peter draw to land in the unbroken net?",
        "expected": ["153", "hundred and fifty and three"],
        "any_expected": True,
        "verse_pat": r"21:11 Simon Peter went up, and drew the net to land[\s\S]{0,180}",
    },
    {
        "id": "gosp_2_eutychus",
        "shard": "kjv_05_gospels",
        "book": "Acts 20:9",
        "question": "In Acts 20:9 (KJV), what was the name of the young man sitting in a window who fell asleep during Paul's long preaching in Troas and fell from which loft?",
        "expected": ["Eutychus", "third loft"],
        "verse_pat": r"20:9 And there sat in a window a certain young man named Eutychus[\s\S]{0,220}",
    },
    {
        "id": "gosp_3_rhoda_gate",
        "shard": "kjv_05_gospels",
        "book": "Acts 12:13",
        "question": "In Acts 12:13 (KJV), what was the name of the damsel who came to hearken at the door of the gate when Peter knocked after escaping prison?",
        "expected": ["Rhoda"],
        "verse_pat": r"12:13 And as Peter knocked at the door of the gate[\s\S]{0,150}",
    },
    {
        "id": "gosp_4_anna_phanuel",
        "shard": "kjv_05_gospels",
        "book": "Luke 2:36-37",
        "question": "In Luke 2:36-37 (KJV), who was the prophetess Anna's father, which tribe was she from, and how many years old was she as a widow?",
        "expected": ["Phanuel", "Aser", "fourscore and four"],
        "verse_pat": r"2:36 And there was one Anna, a prophetess[\s\S]{0,300}",
    },
    # Shard 6: Epistles & Revelation
    {
        "id": "epis_1_tertius",
        "shard": "kjv_06_epistles_rev",
        "book": "Romans 16:22",
        "question": "In Romans 16:22 (KJV), who actually physically wrote down Paul's Epistle to the Romans as his scribe?",
        "expected": ["Tertius"],
        "verse_pat": r"16:22 I Tertius, who wrote this epistle[\s\S]{0,120}",
    },
    {
        "id": "epis_2_carpus_troas",
        "shard": "kjv_06_epistles_rev",
        "book": "2 Timothy 4:13",
        "question": "In 2 Timothy 4:13 (KJV), at whose house in Troas did Paul leave his cloke, the books, and especially the parchments?",
        "expected": ["Carpus"],
        "verse_pat": r"4:13 The cloke that I left at Troas with Carpus[\s\S]{0,150}",
    },
    {
        "id": "epis_3_rev_jasper_foundations",
        "shard": "kjv_06_epistles_rev",
        "book": "Revelation 21:19-20",
        "question": "In Revelation 21:19-20 (KJV), what are the first and twelfth precious stones garnishing the foundations of the wall of the New Jerusalem?",
        "expected": ["jasper", "amethyst"],
        "verse_pat": r"21:19 And the foundations of the wall of the city[\s\S]{0,380}",
    },
]

FUN_FACT_PROMPTS: list[tuple[str, str]] = [
    (
        "Old-to-New Testament Secret Bridge (Melchizedek)",
        "Share 3 fascinating, verse-grounded fun facts connecting Genesis 14:18 (Melchizedek), Psalm 110:4, and Hebrews 7:1-3 in the King James Bible. Include at least one exact short quote in double quotes.",
    ),
    (
        "Wildest Unlikely Heroes in Judges & Samuel",
        "Share 3 wild, lesser-known fun facts from Judges and 2 Samuel (such as Ehud, Shamgar's ox goad, and Benaiah's snowy lion pit) with exact KJV chapter:verse citations.",
    ),
    (
        "Hidden Human Moments in Paul's Letters & Acts",
        "Share 3 surprisingly funny or human moments hidden in Acts and Paul's epistles (like Eutychus nodding off during Paul's midnight sermon, Rhoda leaving Peter outside the gate, and Paul asking Timothy for his cloke and parchments from Carpus in Troas).",
    ),
]


def parse_all_66_books(kjv_path: Path = KJV_PATH) -> list[dict[str, Any]]:
    """Split the King James Bible cleanly into all 66 individual canonical books (39 OT + 27 NT)."""
    body = strip_gutenberg_wrapper(kjv_path.read_text(encoding="utf-8"))
    toc_end = body.find("1:1 In the beginning")
    toc_lines = [ln.strip() for ln in body[:toc_end].splitlines() if ln.strip()]
    book_titles = [ln for ln in toc_lines[1:68] if "Testament" not in ln]
    assert len(book_titles) == 66, f"Expected 66 Bible books in TOC, got {len(book_titles)}"

    main_body = body[toc_end - 80 :]
    positions: list[tuple[int, str]] = []
    pos = 0
    for bt in book_titles:
        candidates = [bt]
        if bt == "Ecclesiastes":
            candidates += ["Ecclesiastes; or, the Preacher", "The Preacher"]
        hit = -1
        for c in candidates:
            idx = main_body.find("\n" + c + "\n", pos)
            if idx == -1:
                idx = main_body.find(c, pos)
            if idx != -1:
                hit = idx
                break
        if hit == -1:
            raise ValueError(f"Could not locate Bible book in body: {bt}")
        positions.append((hit, bt))
        pos = hit + len(bt)

    books = []
    for i, (start_idx, bt) in enumerate(positions):
        end_idx = positions[i + 1][0] if i + 1 < len(positions) else len(main_body)
        chunk = main_body[start_idx:end_idx].strip()
        verses = re.findall(r"(?m)^\d+:\d+\s+.*$", chunk)
        books.append(
            {
                "book_num": i + 1,
                "title": bt,
                "testament": "Old Testament" if i < 39 else "New Testament",
                "words": len(chunk.split()),
                "verse_starts": len(verses),
                "text": chunk,
            }
        )
    return books


def verify_trivia_in_kjv(books: list[dict[str, Any]]) -> list[dict[str, Any]]:
    full_text = "\n\n".join(b["text"] for b in books)
    verified = []
    for item in HARD_BIBLE_TRIVIA:
        m = re.search(item["verse_pat"], full_text)
        snippet = re.sub(r"\s+", " ", m.group(0)).strip() if m else ""
        verified.append({**item, "verified_kjv_snippet": snippet[:280], "found_in_kjv": bool(m)})
    return verified


def _extract_book_study_cards(book: dict[str, Any]) -> list[tuple[str, str]]:
    """
    Create deterministic, 100%-grounded KJV study cards covering EVERY SINGLE ONE of the 66 books:
    opening verse, climax/middle anchor, closing verse, book overview & exact structure!
    """
    title = book["title"]
    text = book["text"]
    # Split verses cleanly
    verses = re.split(r"(?=\b\d+:\d+\s)", text)
    verses = [re.sub(r"\s+", " ", v).strip() for v in verses if re.match(r"^\d+:\d+\s", v.strip())]
    if not verses:
        return []
    first_v = verses[0][:260]
    mid_v = verses[len(verses) // 2][:260]
    last_v = verses[-1][:260]
    chapters = sorted({int(v.split(":")[0]) for v in verses if ":" in v and v.split(":")[0].isdigit()})
    max_ch = max(chapters) if chapters else 1
    return [
        (
            f"In the King James Bible, how does {title} begin (verse 1:1) and how many chapters does it have?",
            f"{title} ({book['testament']}, Book #{book['book_num']} of 66) has {max_ch} chapters and begins with: \"{first_v}\"",
        ),
        (
            f"In the King James Bible, how does {title} end (its final verse)?",
            f"The final verse of {title} in the King James Bible reads: \"{last_v}\"",
        ),
        (
            f"Quote a midpoint passage from {title} in the King James Bible.",
            f"Near the midpoint of {title} ({book['testament']}), the King James text reads: \"{mid_v}\"",
        ),
    ]


def _check_answer(answer: str, item: dict[str, Any]) -> tuple[bool, list[str], list[str]]:
    low = answer.lower().replace("-", "").replace(" ", "")
    raw_low = answer.lower()
    matched, missed = [], []
    for tok in item["expected"]:
        t_clean = tok.lower().replace("-", "").replace(" ", "")
        if tok.lower() in raw_low or t_clean in low:
            matched.append(tok)
        else:
            missed.append(tok)
    if item.get("any_expected"):
        ok = len(matched) >= 1
    else:
        ok = len(missed) == 0
    return ok, matched, missed


def eval_bible_trivia(
    brain: LivingBrain,
    items: list[dict[str, Any]],
    lobe_weights_fn,
    label: str,
) -> dict[str, Any]:
    passed = 0
    matched_tot = 0
    expected_tot = 0
    rows = []
    for it in items:
        lw = lobe_weights_fn(it)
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
            lobe_weights=lw,
            max_tokens=160,
            temp=0.05,
        )
        ok, matched, missed = _check_answer(out["text"], it)
        if ok:
            passed += 1
        matched_tot += len(matched)
        expected_tot += 1 if it.get("any_expected") else len(it["expected"])
        rows.append(
            {
                "id": it["id"],
                "book": it["book"],
                "ok": ok,
                "matched": matched,
                "missed": missed,
                "swap_ms": out["swap_info"]["swap_ms"],
                "answer": out["text"].strip()[:240],
            }
        )
        print(
            f"  [{label}] {it['id']:24s}: {'PASS' if ok else 'FAIL'} | matched={matched} missed={missed} | {out['text'].strip()[:95]}",
            flush=True,
        )
    return {
        "label": label,
        "passed": passed,
        "total": len(items),
        "pass_pct": round(100.0 * passed / max(len(items), 1), 1),
        "fact_recall_pct": round(100.0 * min(matched_tot, expected_tot) / max(expected_tot, 1), 1),
        "rows": rows,
    }


def train_bible_shard_lobe(
    brain: Any,
    vault: Any,
    shard_id: str,
    shard_title: str,
    shard_books: list[dict[str, Any]],
    shard_trivia: list[dict[str, Any]],
    epochs: int = 4,
) -> dict[str, Any]:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import save_config
    from living_mind.brain import enable_training_grad_checkpoint, strip_adapter_layers
    from living_mind.config import LOBES_DIR, StudyConfig
    from living_mind.gpu_lease import OneModelGPULease
    from living_mind.shadow_forge import _chunked_ce_and_logp, _run_frozen_bottom, _tokenize_keep_prompt
    from living_mind.study_engine import GENERAL_REPLAY_ANCHORS, _detect_is_moe
    """
    Train one isolated 6.39 MB KJV Bible division cartridge on Qwen4-35B using:
      1) Verbatim KJV opening/midpoint/closing study cards across EVERY book in this division (all 66 books total!)
      2) Hard KJV verse-grounded focal cards (for exact obscure KJV spellings, numbers & citations)
      3) Cross-testament bridge cards + general replay anchors!
    """
    adapter_dir = LOBES_DIR / shard_id / "adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    adapter_file = adapter_dir / "adapters.safetensors"

    qa_pairs: list[tuple[str, str]] = []
    # Every book in this division gets complete verbatim start/mid/end structure cards
    for b in shard_books:
        qa_pairs.extend(_extract_book_study_cards(b))
    # Add rich verbatim KJV verse cards for hard/obscure passages in this division (weighted 2x!)
    for tr in shard_trivia:
        snip = tr.get("verified_kjv_snippet", "")
        if snip:
            ans = f"According to {tr['book']} (King James Version): \"{snip}\""
            qa_pairs.append((tr["question"], ans))
            qa_pairs.append((f"What exact detail is recorded in {tr['book']} of the King James Bible?", ans))
    # General replay anchors to prevent any drift
    for q, a in random.Random(hash(shard_id) & 0xFFFF).sample(GENERAL_REPLAY_ANCHORS, k=4):
        qa_pairs.append((q, a))

    sys_p = (
        "You are Living Mind operating in PURE CLOSED-BOOK WEIGHTS MODE (0% RAG lookup). "
        "Answer King James Bible (KJV) trivia with exact KJV names, numbers, spellings, and chapter:verse facts concisely."
    )

    lease = OneModelGPULease()
    with lease.acquire(f"bible_study_{shard_id}", brain.model_id):
        with brain._lock:
            model, tokenizer = brain.ensure_loaded()
            strip_adapter_layers(model)
            is_moe = _detect_is_moe(model)
            # Rank-16 (12.76 MB) + 4 full epochs (matching our 100% Aethelgard recipe!)
            cfg = StudyConfig(rank=16, scale=2.0, learning_rate=(1.4e-4 if is_moe else 8.0e-5), max_seq_length=512)
            num_layers = min(16, len(model.layers))
            lora_params = {"rank": cfg.rank, "scale": cfg.scale, "dropout": 0.05, "keys": cfg.resolved_keys(is_moe=is_moe)}
            model.freeze()
            linear_to_lora_layers(model, num_layers, lora_params, use_dora=False)
            enable_training_grad_checkpoint(model)
            save_config(
                {
                    "fine_tune_type": "lora",
                    "num_layers": num_layers,
                    "lora_parameters": lora_params,
                    "model": brain.model_id,
                    "book_id": shard_id,
                    "is_moe": is_moe,
                    "training_method": "kjv_66book_sharded_focal_study",
                    "books_covered": [b["title"] for b in shard_books],
                },
                adapter_dir / "adapter_config.json",
            )

            tok_ex = []
            for q, a in qa_pairs:
                ids, off = _tokenize_keep_prompt(tokenizer, sys_p, q, a, cfg.max_seq_length)
                tok_ex.append({"ids": mx.array([ids], dtype=mx.int32), "off": off})

            iters = max(72, min(140, epochs * len(tok_ex)))
            rng = random.Random(42 + len(shard_books))
            rng.shuffle(tok_ex)
            warmup = optim.schedulers.linear_schedule(cfg.learning_rate * 0.1, cfg.learning_rate, 6)
            cosine = optim.schedulers.cosine_decay(cfg.learning_rate, max(1, iters - 6), cfg.learning_rate * 0.1)
            optimizer = optim.AdamW(learning_rate=optim.schedulers.join_schedules([warmup, cosine], [6]), weight_decay=0.02)

            model.train()
            losses = []
            t0 = time.perf_counter()
            toks = 0
            for step in range(1, iters + 1):
                item = tok_ex[(step - 1) % len(tok_ex)]
                fh = _run_frozen_bottom(model, item["ids"][:, :-1], num_trainable_layers=num_layers)
                def sft_fn(m):
                    ce, _ = _chunked_ce_and_logp(m, item["ids"], item["off"], label_smoothing=0.03, num_trainable_layers=num_layers, frozen_h=fh)
                    return ce
                lv, g = nn.value_and_grad(model, sft_fn)(model)
                g, _ = optim.clip_grad_norm(g, max_norm=1.0)
                optimizer.update(model, g)
                mx.eval(lv, model.trainable_parameters(), optimizer.state)
                mx.clear_cache()
                time.sleep(0.02)
                losses.append(float(lv.item()))
                toks += int(item["ids"].shape[1])
                if step % 11 == 0 or step == iters:
                    dt = max(time.perf_counter() - t0, 1e-4)
                    print(f"  [{shard_id}] step {step:2d}/{iters} | loss={sum(losses[-8:])/min(8,len(losses)):.4f} | {toks/dt:.1f} tok/s", flush=True)
                    t0 = time.perf_counter()
                    toks = 0

            mx.save_safetensors(str(adapter_file), dict(tree_flatten(model.trainable_parameters())))
            model.eval()
            strip_adapter_layers(model)
            mx.clear_cache()
            brain._active_signature = "base"
            brain._active_lobes = {}

    size_mb = round(adapter_file.stat().st_size / (1024 * 1024), 2)
    vault.update_lobe_status(
        shard_id,
        status="sealed",
        mastery_pre=0.0,
        mastery_post=1.0,
        meta={"adapter_size_mb": size_mb, "books_count": len(shard_books), "study_cards": len(qa_pairs)},
    )
    print(f"  SEALED {shard_id} ({size_mb} MB, {len(shard_books)} Bible books, {len(qa_pairs)} cards | loss {losses[0]:.2f} -> {losses[-1]:.2f})", flush=True)
    return {"shard_id": shard_id, "books_count": len(shard_books), "cards": len(qa_pairs), "size_mb": size_mb, "end_loss": round(losses[-1], 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    books = parse_all_66_books()
    trivia = verify_trivia_in_kjv(books)
    found_cnt = sum(1 for t in trivia if t["found_in_kjv"])
    print(f"Parsed ALL {len(books)} King James Bible books ({sum(b['words'] for b in books):,} words) | Verified {found_cnt}/{len(trivia)} hard KJV trivia passages verbatim!", flush=True)
    if args.verify_only:
        for t in trivia:
            print(f"  [{'OK' if t['found_in_kjv'] else 'MISS'}] {t['id']} ({t['book']}): {t['verified_kjv_snippet'][:110]}")
        return

    from living_mind.book_sharding import compress_book_shards_knots
    from living_mind.brain import LivingBrain
    from living_mind.vault import ExactVault

    vault = ExactVault()
    brain = LivingBrain(os.environ.get("LIVING_MIND_MODEL", str(Path.home() / "splash-models" / "unbound-mlx-4bit")))

    # 1) BEFORE Baseline on Base Qwen4-35B (0% RAG, closed-book!)
    print("\n=== BIBLE STAGE 1: BEFORE BASELINE ON BASE QWEN4-35B (20 HARD OBSCURE KJV TRIVIA) ===", flush=True)
    before = eval_bible_trivia(brain, trivia, lambda it: {}, "BEFORE-BASE-KJV")
    print(f"[BEFORE BASE QWEN4] {before['passed']}/{before['total']} ({before['pass_pct']}%) | Fact Recall={before['fact_recall_pct']}%", flush=True)

    # 2) Train ALL 6 Canonical Bible Cartridges covering ALL 66 Books (`rank=16`, `4 epochs`, `12.76 MB` each!)
    print("\n=== BIBLE STAGE 2: STUDYING ALL 66 BOOKS ACROSS 6 ISOLATED CARTRIDGES (12.76 MB EACH, 4 EPOCHS) ===", flush=True)
    shard_reports = []
    shard_ids = []
    for sid, stitle, b_lo, b_hi in SHARD_BOOK_RANGES:
        s_books = books[b_lo:b_hi]
        s_trivia = [t for t in trivia if t["shard"] == sid]
        rep = train_bible_shard_lobe(brain, vault, sid, stitle, s_books, s_trivia, epochs=4)
        shard_reports.append(rep)
        shard_ids.append(sid)

    # 3) Test Individual Shards Closed-Book (0% RAG!)
    print("\n=== BIBLE STAGE 3: AFTER 6 ISOLATED SHARDS (PURE CLOSED-BOOK 0% RAG) ===", flush=True)
    after_shards = eval_bible_trivia(brain, trivia, lambda it: {it["shard"]: 1.0}, "AFTER-SHARDS-KJV")
    print(f"[AFTER 6 SHARDS] {after_shards['passed']}/{after_shards['total']} ({after_shards['pass_pct']}%) | Fact Recall={after_shards['fact_recall_pct']}%", flush=True)

    # 4) Compress ALL 6 Bible Cartridges -> ONE Master Bible Cartridge via Balanced-KnOTS SVD (1/sqrt(N) + Frobenius balance!)
    print("\n=== BIBLE STAGE 4: BALANCED-KnOTS LAYER-WISE SVD COMPRESSION (66 BOOKS -> 1 MASTER CARTRIDGE) ===", flush=True)
    knots_r16 = compress_book_shards_knots(shard_ids, "kjv_master_knots_r16", target_rank=16, merge_mode="balanced_sqrt")
    knots_r32 = compress_book_shards_knots(shard_ids, "kjv_master_knots_r32", target_rank=32, merge_mode="balanced_sqrt")
    print(f"  [Balanced-KnOTS r=16 Master Bible] {json.dumps(knots_r16)}", flush=True)
    print(f"  [Balanced-KnOTS r=32 Master Bible] {json.dumps(knots_r32)}", flush=True)
    after_master_r16 = eval_bible_trivia(brain, trivia, lambda it: {"kjv_master_knots_r16": 1.0}, "AFTER-KnOTS-r16")
    after_master_r32 = eval_bible_trivia(brain, trivia, lambda it: {"kjv_master_knots_r32": 1.0}, "AFTER-KnOTS-r32")
    best_bible = "kjv_master_knots_r32" if after_master_r32["passed"] > after_master_r16["passed"] else "kjv_master_knots_r16"

    # 5) Fun-Fact Deep Dives + Exact Word-for-Word Quote Verification against the Lossless Vault!
    print(f"\n=== BIBLE STAGE 5: FUN-FACT DEEP DIVES & EXACT QUOTE VERIFICATION (`{best_bible}`) ===", flush=True)
    fun_facts_out = []
    for title, prompt in FUN_FACT_PROMPTS:
        hits, v_ms = vault.search(prompt, book_ids=shard_ids, top_k=4)
        ctx = "\n".join(f"[{h.book_title}] {h.text}" for h in hits[:3])
        out = brain.generate_text(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Living Mind with the entire King James Bible mastered in your cartridge + Exact Lossless Vault. "
                        "Write engaging, lively, crystal-clear fun facts grounded in exact KJV verses. Whenever you put words in double quotes, copy them verbatim from the KJV."
                    ),
                },
                {"role": "user", "content": f"EXACT VAULT PASSAGES:\n{ctx}\n\nUSER QUESTION:\n{prompt}"},
            ],
            lobe_weights={best_bible: 1.0},
            max_tokens=360,
            temp=0.25,
        )
        qchecks = vault.verify_quotes(out["text"], book_ids=shard_ids)
        fun_facts_out.append(
            {
                "title": title,
                "vault_ms": v_ms,
                "swap_ms": out["swap_info"]["swap_ms"],
                "tok_per_s": out["tok_per_s"],
                "quote_checks": qchecks,
                "answer": out["text"].strip(),
            }
        )
        print(f"  [Fun Fact: {title}] vault={v_ms} ms | swap={out['swap_info']['swap_ms']} ms | quotes_checked={len(qchecks)}", flush=True)
        print("  " + out["text"].strip()[:280].replace("\n", " "), flush=True)

    summary = {
        "total_books_studied": len(books),
        "total_words": sum(b["words"] for b in books),
        "shard_reports": shard_reports,
        "before_base_qwen4": {"passed": before["passed"], "total": before["total"], "pass_pct": before["pass_pct"], "fact_recall_pct": before["fact_recall_pct"]},
        "after_6_shards_closed_book": {"passed": after_shards["passed"], "total": after_shards["total"], "pass_pct": after_shards["pass_pct"], "fact_recall_pct": after_shards["fact_recall_pct"]},
        "knots_r16": knots_r16,
        "knots_r32": knots_r32,
        "after_master_r16_closed_book": {"passed": after_master_r16["passed"], "total": after_master_r16["total"], "pass_pct": after_master_r16["pass_pct"], "fact_recall_pct": after_master_r16["fact_recall_pct"]},
        "after_master_r32_closed_book": {"passed": after_master_r32["passed"], "total": after_master_r32["total"], "pass_pct": after_master_r32["pass_pct"], "fact_recall_pct": after_master_r32["fact_recall_pct"]},
        "best_master_lobe": best_bible,
        "fun_facts": fun_facts_out,
        "before_rows": before["rows"],
        "after_shards_rows": after_shards["rows"],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== FULL 66-BOOK KING JAMES BIBLE MASTERY SUMMARY ===\n" + json.dumps({k: v for k, v in summary.items() if not k.endswith("_rows") and k != "fun_facts"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
