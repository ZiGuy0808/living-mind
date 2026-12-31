# Living Mind V3

**Plug-in `12.76 MB` neural cartridges ("lobes") + 100% lossless HippoRAG 2 Vault for Apple Silicon MLX — zero catastrophic forgetting.**

Instead of overwriting your base model every time it learns a textbook, codebase, or skill, Living Mind keeps the base model **100% frozen**. Every subject or mega-book lives in its own isolated `12.76 MB` LoRA cartridge asleep on SSD (`0 MB` RAM). When you ask a question, a `~6 ms` CPU router wakes only the 1–2 cartridges you need and hot-swaps them in `~9 ms`.

---

## Verified Live Results (Apple M1 Max 64 GB · Qwen 4 35B-A3B 4-bit MLX)

All benchmarks measured locally on one Mac (`0` cloud teacher calls at inference).

### 1. Four Isolated College STEM Cartridges (`160` Untouched Exam Qs · `0%` Benchmaxxing)
Each subject trained its own `12.76 MB` cartridge (`~12 min` each) on **30% OpenStax college textbooks + 70% worked university derivations** via Hard-Mined On-Policy ORPO (drilling only missed problems), strictly **13-gram deduplicated** (`0` overlap) against held-out `MMLU-Pro` (10-option) and `MATH-500` (L3–L5, SymPy graded):

| Subject (`40` untouched Qs each) | Base Qwen 4 35B | Pure `12.76 MB` Cartridge (`0%` RAG, `0` Tools) | Gain & Speedup |
| :--- | :---: | :---: | :--- |
| **College Physics** (`MMLU-Pro`) | `35.0%` (`14/40`) | **`77.5%` (`31/40`)** | **`+42.5 pts` (`2.21×`) · `21%` faster** |
| **Hard College Math** (`MATH-500` L3–L5) | `45.0%` (`18/40`) | **`70.0%` (`28/40`)** | **`+25.0 pts` (`1.56×`) · `23%` faster** |
| **College Chemistry** (`MMLU-Pro`) | `27.5%` (`11/40`) | **`52.5%` (`21/40`)** | **`+25.0 pts` (`1.91×`) · `28%` faster** |
| **College Biology** (`MMLU-Pro`) | `42.5%` (`17/40`) | **`75.0%` (`30/40`)** *(77.5% w/ Vault)* | **`+32.5 pts` (`+35.0` w/ Vault) · `18%` faster** |
| **4-Subject Average (`160` Qs)** | **`37.5%` (`60/160`)** | **`68.8%` (`110/160`)** | **`+31.3 pts` across all 4 subjects** |

> **Honest caveat:** Forcing textbook RAG + Python unconditionally on *every* prompt hurt calculation subjects (Physics `55%`, Math `35%`, Chemistry `35%`) while boosting Biology (`75.0% → 77.5%`). Tools should be model-invoked on demand, not forced every turn.

### 2. Multi-Domain Results on the Exact Same Frozen Base Model

| Domain / Capability | Verified Live Result |
| :--- | :--- |
| **Full 66-Book King James Bible (`821,119` words)** | `100%` lossless Zstd Vault (`3.33×`, `~70 ms` HippoRAG 2 search) · 20 Hard Obscure KJV Trivia (`0%` RAG): **`70% → 90%`** (`95.6%` exact facts) across 6 isolated `12.76 MB` shards · **`80%` (`16/20`)** compressed into **ONE `12.76 MB` KnOTS SVD Master Cartridge** (`896 ms` CPU) |
| **Unseen Book Closed-Book Mastery (`0%` RAG)** | **`0% → 100%`** (`5/5` on Qwen 4 `12.76 MB`, `6/6` on Qwen 3.5-4B `40.5 MB`) with **`0.0%` forgetting** |
| **Cross-Domain CPU Auto-Router** | **`6/6 (100%)`** across Physics, Math, Chemistry, Biology, Bible, and Fiction in **`5.7–7.6 ms`** on CPU (`0W` GPU) |
| **Unseen Games & Blender 5.1 3D (`6.39 MB`)** | Unseen Trapper's Timber Cabin **`15 → 90/100`** (`218` meshes, `.glb`/`.fbx`); Unseen Modern Glass Studio **`84/100`** zero-shot; Unseen Neon Asteroid Dodger (`90/100`) & Orbital Gravity Sling (`80/100`, `0` console errors) |
| **Stockfish Chess RLVR (`6.39 MB`)** | Thinking-Low (`200`-tok cap) tripled base solve rate (`4.2% → 12.5%`); Blunder-Only ORPO tripled legal moves **`29.2% → 87.5%`** |
| **Qwen 4 MoE MLX Gradient Fix (`shadow_forge.py`)** | `mx.stop_gradient(r * inject_attn)` fixed exploding Hyper-Connection gradients (`1,427,684 → 0.056`) at **`160–273 tok/s`** |
| **Native DeepSeek Harness Plugin (`dsh-living-mind`)** | Always-on `0.0 GB` GPU CPU bridge (`127.0.0.1:8788`), 6 custom-icon tools, passive auto-memorize detector, One-Model-at-a-Time sleep worker, and **Living Mind Hub** sidebar UI |

---

## Architecture

```text
                    ┌────────────────────────────────────────────────────────┐
   User Query ────▶ │   CPU Guarded Auto-Router (~6 ms, 0W GPU) + Daemon     │
                    └────────────┬──────────────────────────────┬────────────┘
                                 │                              │
               ┌─────────────────▼──────────┐    ┌──────────────▼─────────────────────────┐
               │  100% LOSSLESS COLD VAULT  │    │  HOT GUARDED LOBE SLOT (MLX Metal GPU) │
               │  (SQLite + Zstd · 9–70 ms) │    │  • Frozen Base (Qwen3.5-4B / Qwen4 MoE)│
               │  • FTS5 exact match        │    │  • Strict One-Model-at-a-Time GPU Lease│
               │  • int8 semantic vectors   │    │  • 9 ms Hot-Swap / Synapse Mixing      │
               │  • HippoRAG 2 PPR Graph    │    │  • Two-Hat Society (Coder <-> Critic)  │
               │  • Temporal Edges & Quotes │    │  • Neuro-Symbolic Python Sandbox       │
               └────────────────────────────┘    └────────────────────▲───────────────────┘
                                                                      │ 9 ms swap
                                                 ┌────────────────────┴───────────────────┐
                                                 │  SLEEPING ISOLATED CARTRIDGES (0 RAM)  │
                                                 │  • STEM Subjects: 12.76 MB each        │
                                                 │  • 66-Book Bible: 6x 12.76 MB / 1 KnOTS│
                                                 │  • Skills/Critic: 6.39–20 MB (ORPO)    │
                                                 └────────────────────────────────────────┘
```

---

## Quick Start (Any Apple Silicon Mac)

Requires **macOS on Apple Silicon (M1/M2/M3/M4)** and Python `3.12+` (with `uv` recommended).

```bash
git clone https://github.com/ZiGuy0808/living-mind.git
cd living-mind

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[embeddings,chess]"

cp .env.example .env
# Edit .env to choose your MLX model (defaults to mlx-community/Qwen3.5-4B-MLX-4bit for 16 GB+ Macs)
# Launch the local Neural Lab UI at http://127.0.0.1:8787
.venv/bin/python run.py
```

### Use Qwen 4 35B-A3B (32–64 GB Macs)
```bash
export LIVING_MIND_MODEL="/path/to/your/qwen4-35b-a3b-mlx-4bit"
export LIVING_MIND_DATA="./data_qwen4"
.venv/bin/python run.py
```

### Reproduce Benchmarks
```bash
# 1. Unseen Book Closed-Book Mastery (0% RAG)
.venv/bin/python benchmark_living_mind.py

# 2. 4-Subject College Academic STEM Mastery (Physics, Math, Chem, Bio)
PYTHONPATH=. .venv/bin/python tools/run_academic_college_mastery.py

# 3. Full 66-Book King James Bible Mastery + KnOTS SVD Master Lobe
PYTHONPATH=. .venv/bin/python tools/study_entire_bible_qwen4.py

# 4. CLI X-Ray (inspect per-layer weights, indexing health & active cartridges)
.venv/bin/python xray.py
```

---

## Project Layout

- `living_mind/vault.py` — 100% lossless Zstd SQLite Vault, Quad-Hybrid search (**FTS5 + int8 + Entity Graph + HippoRAG 2 PPR**), Temporal Edges, Quote Verifier
- `living_mind/router.py` — `~6 ms` CPU Guarded Auto-Router with IDF title/proper-noun/centroid scoring
- `living_mind/brain.py` — MLX core, `~9 ms` hot-swapper, Exact Rank-Stack Synapse Mixer (Dense + MoE), per-layer weight X-Ray
- `living_mind/study_engine.py` — SEAL + DiSC Top-K Context Distillation + Closed-Book RLVR Exam + Best-Checkpoint Rollback
- `living_mind/academic_arena.py` — OpenStax + worked-derivation Hard-Mined ORPO trainer + SymPy / MMLU-Pro graders
- `living_mind/shadow_forge.py` & `living_mind/critic_forge.py` — Verifier-grounded Shadow-Build ORPO, Qwen 4 Hyper-Connection gradient fix, Execution-Grounded Critic distillation
- `living_mind/iq_engine.py` — Two-Hat Society (`~9 ms` swap + Hard Monotonicity Rollback Guard) & Neuro-Symbolic Python sandbox
- `living_mind/daemon.py` & `living_mind/gpu_lease.py` — Zero-Click inbox watcher, SQLite WAL sleep queue, KnOTS SVD compressor, `fcntl.flock` One-Model GPU Lease
- `living_mind/dsh_bridge.py` & `dsh-living-mind/` — Always-on `0.0 GB` GPU CPU bridge (`127.0.0.1:8788`) and native DeepSeek Harness plugin + Hub UI
- `data_factory/` — Clean, reusable multi-branch datasets (13-gram deduped College STEM, KJV Bible/Valdris, Blender 5.1/Godot 4.7, Chess)
- `docs/index.html` — Interactive GitHub Pages showcase

---

## Security & Privacy

Living Mind runs **100% locally** (`127.0.0.1`-only servers, zero telemetry, gitignored secrets/weights, strict path-traversal & sensitive-directory guards on document ingestion and lobe deletion). See [SECURITY.md](SECURITY.md) and [LICENSE](LICENSE) (MIT).
