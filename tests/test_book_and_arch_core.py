"""CPU-only tests for W404: unseen long book, arch-core deck/index, and hybrid cache probe dry-run."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_tool_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_arch = _load_tool_module("build_codebase_arch_core", "tools/build_codebase_arch_core.py")
_book = _load_tool_module("build_unseen_long_book", "tools/build_unseen_long_book.py")
lookup_symbol = _arch.lookup_symbol
load_benchmark_questions = _arch.load_benchmark_questions
BookAntiLeakFilter = _book.AntiLeakFilter


def _run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd or REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )


def test_veridian_book_bench_and_deck(tmp_path: Path) -> None:
    out_book = tmp_path / "veridian_50k_book.md"
    out_bench = tmp_path / "veridian_50k_bench.json"
    out_deck = tmp_path / "veridian_50k_study_deck.jsonl"

    r = _run([
        sys.executable,
        "tools/build_unseen_long_book.py",
        "--out-book", str(out_book),
        "--out-bench", str(out_bench),
        "--out-deck", str(out_deck),
    ])
    assert r.returncode == 0, f"build_unseen_long_book failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    assert out_book.exists()
    assert out_bench.exists()
    assert out_deck.exists()

    book_text = out_book.read_text(encoding="utf-8")
    word_count = len(book_text.split())
    assert word_count >= 50000, f"word_count too small: {word_count}"

    # no broken sentence fragments: each chapter section must include its own
    # opening / continuity / closing lead sentences (these were dropped when
    # _w() swallowed its first arg).
    for i in range(1, 21):
        # opening sentence is present in the chapter body
        assert f"Chapter {i}:" in book_text
        assert f"Continuity note for Chapter {i}." in book_text
        assert f"Closing note for Chapter {i}." in book_text
    # spot-check that chapter 1 body starts with the chapter sentence (not a fragment)
    assert "## Chapter 1: The Keel of Kestrel Docks\n\nChapter 1: The Keel of Kestrel Docks." in book_text
    # chapter 2 opening first sentence must not be missing
    assert "## Chapter 2: The Lattice of Orin Forge\n\nChapter 2: The Lattice of Orin Forge." in book_text
    # no orphaned lowercase-start body after heading (common fragment symptom)
    import re as _re
    bad_fragments = _re.findall(r"## Chapter \d+:[^\n]+\n\n[a-z]", book_text)
    assert not bad_fragments, f"chapter bodies start with broken fragments: {bad_fragments[:3]}"

    bench = json.loads(out_bench.read_text(encoding="utf-8"))
    questions = bench["questions"]
    assert len(questions) == 60
    cats = Counter(q["category"] for q in questions)
    assert cats["forward"] == 20
    assert cats["reverse"] == 20
    assert cats["multi_hop"] == 20

    deck_cards = [json.loads(line) for line in out_deck.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(deck_cards) >= 100  # multi-angle bidirectional coverage
    per_ch = Counter(c["chapter"] for c in deck_cards)
    assert all(per_ch[i] >= 8 for i in range(1, 21))

    # 0 exact/normalized/10-gram question overlap with study deck
    leak_filter = BookAntiLeakFilter([q["question"] for q in questions])
    kept, filtered = leak_filter.filter_cards(deck_cards)
    assert filtered == 0, f"deck leaked {filtered} questions into study deck"
    assert len(kept) == len(deck_cards)


def test_arch_core_deck_and_symbol_index(tmp_path: Path) -> None:
    out_deck = tmp_path / "arch_core_deck.jsonl"
    out_index = tmp_path / "lm_symbol_index.sqlite"

    r = _run([
        sys.executable,
        "tools/build_codebase_arch_core.py",
        "--repo-root", str(REPO_ROOT),
        "--out-deck", str(out_deck),
        "--out-index", str(out_index),
    ])
    assert r.returncode == 0, f"build_codebase_arch_core failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    assert out_deck.exists()
    assert out_index.exists()

    cards = [json.loads(line) for line in out_deck.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(cards) >= 1500, f"expected >=1500 cards, got {len(cards)}"

    # 8x multi-angle coverage: each subject should appear multiple times (angles)
    subj_counts = Counter((c["source_file"], c["subject"]) for c in cards)
    assert subj_counts, "no subjects found"
    # At least some invariants have full 8-angle coverage
    has_multi_angle = sum(1 for v in subj_counts.values() if v >= 4)
    assert has_multi_angle >= 100, f"too few multi-angle subjects: {has_multi_angle}"

    # 0 leak against bench_codebase_arch.py
    bench_questions = load_benchmark_questions(REPO_ROOT / "benchmarks" / "bench_codebase_arch.py")
    assert len(bench_questions) >= 20
    ArchAntiLeakFilter = _arch.AntiLeakFilter
    kept, filtered = ArchAntiLeakFilter(bench_questions).filter_cards(cards)
    assert filtered == 0, f"arch-core deck leaked {filtered} cards against bench_codebase_arch.py"
    assert len(kept) == len(cards)

    # SQLite FTS5 lookup_symbol accuracy
    hits = lookup_symbol(out_index, "OneModelGPULease", limit=10)
    assert hits, "lookup_symbol returned no results for OneModelGPULease"
    assert any(h["name"] == "OneModelGPULease" and h["file"] == "living_mind/gpu_lease.py" for h in hits)

    hits2 = lookup_symbol(out_index, "ExactVault", limit=10)
    assert any(h["name"] == "ExactVault" and h["file"] == "living_mind/vault.py" for h in hits2)

    hits3 = lookup_symbol(out_index, "build_arch_core", limit=10)
    assert any(h["name"] == "build_arch_core" and h["file"].endswith("build_codebase_arch_core.py") for h in hits3)


def test_probe_qwen4_hybrid_cache_dry_run(tmp_path: Path) -> None:
    out = tmp_path / "qwen4_hybrid_cache_probe.json"
    r = _run([
        sys.executable,
        "tools/probe_qwen4_hybrid_cache.py",
        "--dry-run",
        "--out", str(out),
    ])
    assert r.returncode == 0, f"probe dry-run failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    assert out.exists()
    verdict = json.loads(out.read_text(encoding="utf-8"))
    assert verdict["status"] == "dry_run_mock"
    assert verdict["pass"] is True
    assert verdict["top5_token_match"] is True
    assert "ArraysCache" in verdict["cache_types"]
    assert "KVCache" in verdict["cache_types"]
    assert verdict["prefix_tokens"] == 512
    assert "max_abs_logit_diff" in verdict
    assert "cosine_similarity" in verdict

    # static guard: cache helpers must come from mlx_lm.models.cache (not mlx_lm.utils)
    probe_src = (REPO_ROOT / "tools" / "probe_qwen4_hybrid_cache.py").read_text(encoding="utf-8")
    assert "from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache, save_prompt_cache" in probe_src
    assert "from mlx_lm.utils import load_prompt_cache, make_prompt_cache, save_prompt_cache" not in probe_src
    # cache-fidelity comparison must use a single probe token and must NOT re-feed prefix into restored cache
    assert "probe_tok = mx.array([[tokens[args.prefix_tokens]]])" in probe_src
    assert "model(probe_tok, cache=cache)" in probe_src
    assert "model(probe_tok, cache=restored_cache)" in probe_src
    assert "model(prefix, cache=restored_cache)" not in probe_src
