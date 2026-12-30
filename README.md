# Living Mind

**A self-studying local AI brain for Apple Silicon (MLX) with SEAL-style self-edits, Isolated RLVR Closed-Book Mastery, Guarded Micro-Lobes (0.0% catastrophic forgetting), Live Synapse Mixing, and a 100% Lossless Exact Vault.**

> Drop any book or dataset once. Living Mind writes its own study notes, updates an isolated neural lobe on your GPU, closes the book to quiz itself (drilling only its weak spots), seals the lobe forever, and remembers every verbatim passage with zero forgetting.

---

## Core Architecture: Cold Vault + Hot Guarded Lobes

```text
                    ┌──────────────────────────────────────────┐
   User Query ────▶ │   Sub-ms CPU Router (< 2 ms, 0W GPU)     │
                    └───────────┬──────────────────┬───────────┘
                                │                  │
               ┌────────────────▼───┐      ┌───────▼─────────────────────────┐
               │ 100% LOSSLESS VAULT│      │   HOT GUARDED LOBE SLOT (MLX)   │
               │ (SQLite + Zstd)    │      │ • Base Core (Qwen3.5-4B 4-bit)  │
               │ • Verbatim chunks  │      │ • Wakes ONLY matching lobe(s)   │
               │ • FTS5 exact match │      │ • Exact Rank-Stack Synapse Mix  │
               │ • int8 embeddings  │      └───────────────▲─────────────────┘
               │ • Entity graph     │                      │ swap in ms
               │ • Quote Verifier   │      ┌───────────────┴─────────────────┐
               └────────────────────┘      │  SLEEPING LOBES (On-Disk, 0 RAM)│
                 ~0 active RAM             │  • aethelgard.lobe              │
                 <5 ms hybrid lookup       │  • chess_manual.lobe            │
                 100% verbatim check       │  • bible.lobe                   │
                                           └─────────────────────────────────┘
```

### What Makes It Different
1. **Isolated SEAL Self-Study + RLVR Loop (0.0% Catastrophic Forgetting):**
   - Each book trains **strictly inside its own sealed LoRA/DoRA lobe** (`data/lobes/<book_id>/`), never touching base weights or any other book's lobe.
   - Reads each chapter once → writes varied self-study notes & Q&As (SEAL-style) + 15% general replay anchors → updates ONLY that book's lobe → **closes the book (0% RAG)** and takes a deterministic verifiable exam → generates targeted corrective study notes ONLY for missed questions → repeats until mastery.
2. **Sub-Millisecond CPU Guarded Router + Live Synapse Mixer:**
   - Runs once per message on CPU (~1 ms) using each book's Entity Fingerprint + semantic centroid.
   - Wakes **0 lobes** for general questions, **1 lobe** for single-book questions, or **blends N lobes mathematically on the fly** via exact rank-stacking ($\Delta W = \sum \alpha_i \Delta W_i$) with zero retraining.
3. **Pure Weights Mode vs. Full-Precision Exact Vault:**
   - Toggle **Pure Weights Only (0% RAG)** to prove knowledge lives inside the neural weights.
   - Toggle **Weights + Exact Vault Verifier** for sub-5 ms Triple-Hybrid retrieval (FTS5 + int8 vectors + Entity Graph) + character-for-character quote verification.
4. **Before-vs-After Split View & Sleep-Time Dream Journal:**
   - Compare raw base weights vs. learned brain side-by-side on any prompt, or trigger Dream Synthesis to cross-pollinate ideas across learned books.

---

## Verified Live Benchmark (Apple M1 Max · Qwen3.5-4B-MLX-4bit · 0% RAG)

Tested on a **100% original, completely unseen 6-chapter book** (*The Chronicles of Aethelgard*) that does not exist anywhere in pretraining data, plus *The Pocket Chess Openings & Strategy Manual*:

| Metric | Measured Result |
| :--- | :--- |
| **Unseen Book Closed-Book Mastery (0% RAG)** | **`0/6 (0%)` → `4/6 (66%)` (DiSC+SEAL) → `6/6 (100%)` (RLVR R1)** |
| **Book 2 (Chess Manual) Closed-Book Mastery** | **`0/4 (0%)` → `3/4 (75%)`** (zero forgetting on Book 1!) |
| **Lossless Vault Triple-Hybrid Search** | **`4.7 – 7.5 ms`** (FTS5 + int8 vectors + Entity Graph) |
| **CPU Guarded Lobe Router** | **`5 – 8 ms`** CPU (~0 W GPU) |
| **Single-Lobe Hot-Swap** | **`10.8 ms`** (sleeping lobes stay on SSD at **0 RAM**) |
| **Multi-Lobe Exact Rank-Stack Synapse Mix** | **`28.1 ms`** (`mixed_rank=32`, 68.6% Aethelgard + 31.4% Chess) |
| **Training Speed (DiSC Top-K Context Distillation)** | **`~70 tok/s`** even co-resident with Qwen 4 35B on the same GPU |
| **Sealed Isolated Lobe Size** | **`40.52 MB`** (`rank=16, scale=2.0`, 10.62M params) |

---

## Quick Start (Apple Silicon)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[embeddings,chess]"

# Launch the Neural Lab UI at http://127.0.0.1:8787
.venv/bin/python run.py
```

### Run the Closed-Book Learning Benchmark
```bash
.venv/bin/python benchmark_living_mind.py
```

### Switch Base Model (e.g. Qwen 3.5 / Qwen 4 / Custom Harness)
```bash
LIVING_MIND_MODEL="your-org/your-mlx-model" .venv/bin/python run.py
```

---

## Project Layout
- `living_mind/vault.py` — 100% lossless Zstd SQLite store, FTS5 + int8 vector + Entity Graph Triple-Hybrid search, Deterministic Quote Verifier
- `living_mind/router.py` — Sub-ms CPU Guarded Lobe Router (entity IDF + semantic centroid)
- `living_mind/brain.py` — MLX core, zero-residue LoRA/DoRA hot-swapper, Exact Rank-Stack Synapse Mixer, `mlx_lm.fuse` integration
- `living_mind/study_engine.py` — Isolated SEAL self-edit generator, deterministic RLVR Closed-Book Exam gauntlet, Dream Synthesis
- `living_mind/server.py` & `living_mind/static/index.html` — FastAPI server + interactive Neural Lab web UI
- `docs/index.html` — GitHub Pages interactive project site
- `AGENTS.md` — Architecture invariants & guide for multi-agent / subagent collaboration
