# WAVE 2 · TRACK W202 — Codebase Active-Recall Study Deck Builder (`tools/build_codebase_deck.py`)

**Worktree:** `/tmp/lm-wave2/w202`
**Branch:** `wave2/w202-codebase-study-deck`
**Python Venv:** `/Users/ziongreen/.gemini/antigravity/scratch/living-mind/.venv/bin/python`
**Shared Data Dir (READ-ONLY):** `LIVING_MIND_DATA=/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_qwen4`
**War-Room Chat:** `python3 /Users/ziongreen/.gemini/antigravity/scratch/living-mind/swarm/post_chat.py --sender W202 --topic <TOPIC> --msg "..."`

## Hard Safety Rules
- **0.0 GB GPU ONLY:** Do NOT load any MLX model, do NOT touch live servers or `~/.dsh`.
- **Branch Isolation:** Commit ONLY to `wave2/w202-codebase-study-deck` and push `git push -u origin wave2/w202-codebase-study-deck`. NEVER touch `main`.
- **Privacy & Anti-Cheat:** Never read `data_factory/frontier_logs/`. Never copy or paraphrase the exact 30 test questions from `benchmarks/bench_codebase_arch.py` into the training deck!

## Owned Files
- `tools/build_codebase_deck.py` (new)
- `tests/test_codebase_deck.py` (new)

## Deliverables
1. **`tools/build_codebase_deck.py`:**
   - Pure-Python AST + source-tree analyzer that converts any local Python/JS/Shell repo (defaulting to the current `living-mind` repo, excluding `.git/`, `.venv/`, `data*/`, `swarm/`, `benchmarks/bench_codebase_arch.py`) into a clean JSONL active-recall study deck (`prompt`, `completion`, `category`, `source_file`).
   - Generates **bidirectional (forward + reverse)** architectural cards covering:
     - Module / file ownership & responsibilities
     - Public classes, functions, endpoints (`@app.get`/`@app.post`), and CLI entrypoints
     - Key constants, ports, and cross-module import/data-flow relationships
   - **Strict Anti-Leak Filter:** Automatically loads `benchmarks/bench_codebase_arch.py` (if present) and rejects any generated card with `>= 10`-gram overlap or normalized-prompt match against the 30 held-out test questions, reporting exact counts (`cards_kept`, `cards_filtered_overlap`).
   - Supports `--repo-path`, `--out`, `--max-cards`, and `--dry-run` (runs full generation + anti-leak check without writing files).
2. **`tests/test_codebase_deck.py` (0.0 GB GPU):**
   - Verifies AST extraction on `living_mind/`, bidirectional card format, `0` leak against `bench_codebase_arch.py`, `0` inclusion of `frontier_logs` or `bench_codebase_arch.py`, and `--dry-run` exit code 0.

## Verification & Push
1. Run `PYTHONPATH=. /Users/ziongreen/.gemini/antigravity/scratch/living-mind/.venv/bin/python tools/build_codebase_deck.py --dry-run` — exit 0.
2. Run `PYTHONPATH=. /Users/ziongreen/.gemini/antigravity/scratch/living-mind/.venv/bin/python -m pytest -q tests/` — ALL PASS.
3. Commit cleanly to `wave2/w202-codebase-study-deck` and run `git push -u origin wave2/w202-codebase-study-deck`.
4. Post `W202_DONE` with commit hash, card counts, and test results to `SHARED_CHAT.md`.
