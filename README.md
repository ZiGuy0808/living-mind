# Living Mind V3

**A self-improving local AI brain for Apple Silicon (MLX) uniting SEAL + DiSC Closed-Book Mastery, Shadow-Build ORPO Craft Distillation, Execution-Grounded Critic Taste Distillation, a `10 ms` Two-Hat IQ Society, Neuro-Symbolic Python Verification, HippoRAG 2 Multi-Hop Memory, KnOTS SVD Lobe Compression, and a Zero-Click Autonomous Sleep Daemon — all with `0.0%` catastrophic forgetting.**

> Drop any book or dataset once (or let it shadow-build games & code alongside DeepSeek-V4.1-Flash). Living Mind distills knowledge, craft, and engineering taste into tiny `20–40 MB` isolated neural lobes on your Mac GPU, enforces strict One-Model-at-a-Time GPU leasing, and backs every verbatim fact with a `<10 ms` Quad-Hybrid Lossless Vault.

---

## V3 Core Architecture: Frozen Core + 3 Isolated Pathways + IQ Society

```text
                    ┌────────────────────────────────────────────────────────┐
   User Query ────▶ │   CPU Guarded Router (~5-8 ms, 0W GPU) + Sleep Daemon  │
                    └────────────┬──────────────────────────────┬────────────┘
                                 │                              │
               ┌─────────────────▼──────────┐    ┌──────────────▼─────────────────────────┐
               │  100% LOSSLESS COLD VAULT  │    │  HOT GUARDED LOBE SLOT (MLX Metal GPU) │
               │  (SQLite + Zstd · ~9 ms)   │    │  • Frozen Base (Qwen3.5-4B / Qwen4 MoE)│
               │  • FTS5 exact match        │    │  • Strict One-Model-at-a-Time GPU Lease│
               │  • int8 semantic vectors   │    │  • 10 ms Hot-Swap / 28 ms Synapse Mix  │
               │  • HippoRAG 2 PPR Graph    │    │  • Two-Hat Society (Coder ⇄ Critic)    │
               │  • Temporal Edges (valid)  │    │  • Neuro-Symbolic Python Sandbox       │
               │  • Exact Quote Verifier    │    └────────────────────▲───────────────────┘
               └────────────────────────────┘                         │ 9–11 ms swap
                                                 ┌────────────────────┴───────────────────┐
                                                 │  SLEEPING ISOLATED LOBES (SSD, 0 RAM)  │
                                                 │  • Book Lobes:   40 MB (SEAL+DiSC+RLVR)│
                                                 │  • Skill Lobes:  20 MB (Shadow ORPO)   │
                                                 │  • Critic Lobe:  20 MB (DeepSeek Taste)│
                                                 │  • KnOTS SVD:    Compress N -> 1 (CPU) │
                                                 └────────────────────────────────────────┘
```

### The 3 Isolated Learning Pathways (Zero Catastrophic Forgetting)
1. **Book Mastery (`living_mind/study_engine.py` — SEAL + DiSC + RLVR):**
   - Generates **SEAL** Allen-Zhu Focal Rewriting & Bidirectional QA cards, runs **DiSC Top-K (`K=32`) Symmetric JS-KL Context Distillation** (0 extra RAM), and drills weak spots via a **Closed-Book RLVR Exam Loop** with a Best-Checkpoint Rollback Guard.
2. **Skill & Craft Mastery (`living_mind/shadow_forge.py` — Shadow-Build ORPO):**
   - Compares Student vs. MIT-licensed **DeepSeek-V4.1-Flash** (`$0.003`/game), executes every candidate in a **6-frame headless Node VM Canvas/Audio/Input harness**, and trains an isolated `20.26 MB` skill lobe via **Tail-Safe Metal-Kernel Split-Pass ORPO** (`~195 tok/s` on M1 Max, 18× lower logits RAM via 192-token checkpointed `lm_head` chunks).
3. **Critic & Taste Distillation (`living_mind/critic_forge.py` — Execution-Grounded Judge):**
   - Distills DeepSeek's engineering standards into an isolated `20.26 MB` **`deepseek_critic.lobe`** calibrated on real Node VM execution logs (`37%` clean `SHIP` positive ratio) outputting structured `<rubric><issues><verdict>` (`SHIP | REVISE_LOCAL | ESCALATE_TEACHER`).

### Runtime IQ Multipliers (`living_mind/iq_engine.py` — 0 Extra GPU RAM)
- **Two-Hat Society (`~9 ms` Swap):** `game_craft_deepseek` drafts → Node VM runs 6 frames → **`9.1 ms` fresh-context swap** to `deepseek_critic.lobe` (breaks self-confirmation bias) → **`8.9 ms` swap** back for surgical revision protected by a **Hard Monotonicity Rollback Guard** (automatically rejects any edit that introduces a runtime regression).
- **Neuro-Symbolic Python Sandbox:** Offloads arithmetic, combinatorics, and logic to isolated local Python execution with automatic stderr self-correction.

---

## Verified Live V3 Benchmarks (Apple M1 Max · Qwen3.5-4B-MLX-4bit)

All benchmarks measured live on local M1 Max hardware (`0%` RAG in Pure Weights tests, `0` Teacher API calls at inference):

| Capability | Verified Live Result |
| :--- | :--- |
| **Unseen Book Closed-Book Mastery (0% RAG)** | **`0/6 (0%)` → `4/6 (66%)` [DiSC+SEAL] → `6/6 (100%)` [RLVR R1]** (*Chronicles of Aethelgard*, `40.52 MB`) |
| **Book 2 (Chess Manual) Closed-Book Mastery** | **`0/4 (0%)` → `3/4 (75%)`** with **`0.0%` forgetting** on Book 1 |
| **Shadow-Build ORPO — Flappy Bird (0 Teacher at Inference)** | **`0/100` → `90/100`** (`js_ok=True`, `runtime_ok=True`, **`1,482` real Canvas draws**, `tool_valid=True`, `20.26 MB`) |
| **Shadow-Build ORPO — UNSEEN Asteroid Dodger (Zero-Shot Transfer)** | **`0/100` → `80/100`** (`js_ok=True`, `runtime_ok=True`, `tool_valid=True`, never trained on!) |
| **Metal-Kernel Hybrid GatedDeltaNet ORPO Throughput** | **`192–203 tok/s`** on full 3,500-token trajectories (20–40× speedup, watchdog-safe 2-stage split) |
| **DeepSeek Critic & Taste Lobe (`deepseek_critic.lobe`)** | **`100%` (`6/6`) SHIP-vs-defect calibration** in **`158s`** (`20.26 MB`, `r=8, scale=2.0`) |
| **Two-Hat Society (Unseen Neon Pong + Rollback Guard)** | **`9.14 ms` Critic swap / `8.92 ms` Coder swap**, **`591` draws**, Rollback Guard blocked runtime regression! |
| **Neuro-Symbolic Python Solver (`rStar2-Agent`)** | **`100%` exact verified answer (`1653`)** in **1 round** |
| **HippoRAG 2 Quad-Hybrid Vault Search + Temporal Edges** | **`9.21 ms`** warm search (`FTS5 + int8 + Entity Graph + PPR`) + automatic multi-hop bridge chains |
| **KnOTS Low-Rank SVD Multi-Lobe Compression (CPU)** | **`561–691 ms` CPU** to compress two `40.52 MB` lobes into one compact `20.26 MB` `r=16` lobe |
| **Zero-Click Inbox Sleep Daemon + Strict GPU Lease** | Auto-ingests `data/inbox/*.{txt,md,pdf}` on CPU + durable SQLite WAL queue + `fcntl.flock` One-Model Lease |

### Verified Live Benchmarks on Qwen 4 35B-A3B MoE (`Qwen4-35B-A3B-Unbound-MLX-4bit` · 40 Layers · 256 Experts)

Native `qwen4_moe -> qwen4_exp` support (`shared_expert` + `self_attn` dense-path LoRA + PR #2207 `stop_gradient(ids)` + checkpointed Metal-kernel hybrid backbone + hardened 93-frame Play+Restart+DOM+NaN+Motion verifier):

| Capability (Qwen 4 35B-A3B) | Verified Live Result |
| :--- | :--- |
| **Unseen Book Closed-Book Mastery (0% RAG)** | **`0/5 (0%)` → `2/5` [RLVR R1] → `5/5 (100% pass, 100% fact recall)`** in **`12.76 MB`** lobe at **`147–165 tok/s`** |
| **Shadow-Build Masked-Prefix ORPO Training Speed** | **`172–179.6 tok/s`** on full 3,500-token trajectories → tiny **`6.39 MB`** isolated skill lobe |
| **Unseen Neon Asteroid Dodger (0 Teacher, Live Chrome Verified)** | **`80/100` → `90/100`** (`4,286` draws, **0 console errors**, live playable score `0 → 1,123`, clean Space restart!) |
| **Unseen Orbital Gravity Sling (0 Teacher, Live Chrome Verified)** | **`80/100`** (`16,118` draws, **0 console errors**, live orbital physics, planet halo, probe trail, orbs & moons!) |
| **Zero Catastrophic Forgetting (Book Lobe after Skill ORPO)** | `12.76 MB` Aethelgard lobe recalled *"528 vibrations per second"* & *"exile to the Mistlands"* verbatim (`0%` RAG!) |
| **Full 66-Book King James Bible (`821,119` words, `24,609` passages)** | `100%` lossless Zstd (`3.33×`), `~70 ms` full-Bible HippoRAG 2 search; **20 Hard Obscure KJV Trivia (`0%` RAG): `14/20 (70%)` → `18/20 (90.0% pass, 95.6% exact KJV fact recall)`** across 6 isolated `12.76 MB` cartridges (`16/20 = 80%` folded into **ONE `12.76 MB` KnOTS SVD Master Cartridge** in `896 ms`!) |
| **Unseen 6-Volume *Codex of Valdris* Multi-Shard Routing & Forgetting** | **`100%` (`12/12`) Auto-Router accuracy** in `7–10 ms` CPU + `20` cross-volume HippoRAG 2 bridges + **`0.0%` forgetting (`2/2`)** on *Aethelgard* |
| **4-Subject College Academic STEM Mastery (`160` Untouched Hard Qs, `0%` Benchmaxxing)** | **Average `37.5% → 68.8%` (`+31.3 pts`)** across 4 isolated `12.76 MB` cartridges (`0%` RAG, `18–28%` faster!): **Physics (`MMLU-Pro`) `35.0% → 77.5%` (`+42.5`)**, **Math (`MATH-500` L3–L5, SymPy) `45.0% → 70.0%` (`+25.0`)**, **Chemistry (`MMLU-Pro`) `27.5% → 52.5%` (`+25.0`)**, **Biology (`MMLU-Pro`) `42.5% → 75.0%` (`77.5%` w/ OpenStax Vault, `+35.0`)**, **`6/6 (100%)` Cross-Domain Auto-Router** in `5.7–7.6 ms` CPU! |
| **Native DeepSeek Harness Plugin (`dsh-living-mind`)** | Full Cordis plugin + always-on **0.0 GB GPU CPU Bridge (`:8788`)**, 6 native tools with unique custom SVG icons in chat, auto-memorize turn detector, strict One-Model-at-a-Time `modelctl` Sleep Study worker, and a dedicated **Living Mind Hub** sidebar page |
| **Gaming AAA 3D (`branch/gaming-aaa`, `6.39 MB` Blender 5.1 Lobe)** | Unseen Trapper's Timber Cabin **`15/100 → 90/100`** (`218` meshes, `2,920` tris, `.glb`/`.fbx` after 1-line surgical patch); Unseen Modern Rooftop Glass Studio **`84/100` zero-shot Draft 1** (`67` meshes, `17` PBR mats, `probe=True`, zero style leakage!) |
| **Critical Thinking & Chess (`branch/critical-thinking`, Thinking-Low)** | Hard Thinking-Low (`200`-tok cap) tripled base solve rate (`4.2% → 12.5%`); Blunder-Only ORPO `chess_tactics` (`6.39 MB`, `230–273 tok/s`) tripled legal moves **`29.2% → 87.5%`** |
| **Qwen 4 Hyper-Connection Gradient Fix (`shadow_forge.py`)** | `mx.stop_gradient(r * inject_attn)` fixed `1,427,684` → **`0.056`** healthy gradients across all 16 trainable layers at **`160–273 tok/s`** |

### Reusable Multi-Branch `data_factory/` & Git Branches
Every branch's reusable blueprints, JSONL datasets, harvested frontier `"thinking"` traces (`data_factory/frontier_logs/`), OpenStax college textbooks & worked university derivations (`data_factory/academic/`, strictly 13-gram deduped), Godot 4.7 shaders, Blender 5.1 generators, KJV Bible/Valdris knowledge corpora, and reproduction scripts live cleanly in [`data_factory/`](data_factory/README.md) across four domain git branches (`branch/gaming-aaa`, `branch/critical-thinking`, `branch/knowledge-engineering`, `branch/academic-college`) plus `main`.

---

## Quick Start (Apple Silicon)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[embeddings,chess]"

# Optional: add OPENROUTER_API_KEY to .env (see .env.example) for Shadow-Build & Critic Forges
# Launch the Living Mind V3 Neural Lab at http://127.0.0.1:8787
.venv/bin/python run.py
```

### Run Benchmarks & Inspector Tools
```bash
# Unseen Book Closed-Book Mastery benchmark (0% RAG)
.venv/bin/python benchmark_living_mind.py

# Inspect exact per-layer weights, indexing audit & active lobes from CLI
.venv/bin/python xray.py

# Drop books into data/inbox/ for zero-click automatic Vault ingest + Sleep-Time queue!
```

### Switch Base Model (e.g., Qwen 4 35B-A3B MoE)
```bash
# Auto-detects MoE layers (`switch_mlp` + `shared_expert`) & avoids unstable linear_attn decay gates
LIVING_MIND_MODEL="your-org/qwen4-35b-a3b-mlx" .venv/bin/python run.py
```

---

## Project Layout
- `living_mind/vault.py` — 100% lossless Zstd SQLite store, Quad-Hybrid search (**FTS5 + int8 + Entity Graph + HippoRAG 2 PPR**), Temporal Edge invalidation, Multi-Hop Chain Finder, Exact Quote Verifier
- `living_mind/router.py` — CPU Guarded Lobe Router (`~5–8 ms`, 0W GPU) with full candidate X-Ray
- `living_mind/brain.py` — MLX core, `10 ms` hot-swapper, Exact Rank-Stack Synapse Mixer (Dense + MoE), per-layer weight X-Ray, `mlx_lm.fuse`
- `living_mind/study_engine.py` — Isolated SEAL + DiSC Top-K Context Distillation + RLVR Closed-Book Exam + Best-Checkpoint Rollback + Dream Synthesis
- `living_mind/shadow_forge.py` — Shadow-Build ORPO Forge, 6-frame headless Node VM Canvas/Audio verifier, Metal-kernel 2-stage hybrid backbone, Playable Arena generator
- `living_mind/critic_forge.py` — Execution-Grounded DeepSeek Critic & Taste Distillation (`deepseek_critic.lobe`)
- `living_mind/iq_engine.py` — `10 ms` Two-Hat Society with Hard Monotonicity Rollback Guard + Neuro-Symbolic Python Sandbox
- `living_mind/daemon.py` — Zero-Click `data/inbox/` watcher, durable SQLite WAL sleep queue, KnOTS low-rank SVD multi-lobe compressor
- `living_mind/gpu_lease.py` — Crash-safe `fcntl.flock` strict One-Model-at-a-Time GPU Lease
- `living_mind/book_sharding.py` — Bible-scale & multi-volume semantic sub-lobe sharder (`821K` words, 66 books → 6 isolated cartridges + KnOTS SVD Master Lobe)
- `living_mind/branches.py` & `living_mind/transcript_harvester.py` — First-class 3-branch registry (`gaming_aaa`, `critical_thinking`, `knowledge_engineering`) & automatic frontier `"thinking"` + tool-call trace harvester (`lm_trace_v1`)
- `living_mind/blender_verifier.py` & `living_mind/chess_arena.py` — Headless Blender 5.1 ground-truth telemetry/probe verifier & Stockfish 19 Lichess Win% blunder-only arena
- `living_mind/server.py` & `living_mind/static/index.html` — FastAPI server + V3 Neural Lab, 3-Branch Explorer, Harvested Trace Viewer & Forge/IQ Dashboard
- `data_factory/` — Reusable multi-branch Blender 5.1 AAA scripts, Godot 4.7 shaders, DeepSeek props, Neon Critic rubrics, Chess puzzles/critics, 6-Volume *Codex of Valdris*, KJV Bible corpus & harvested frontier thinking logs (see `data_factory/README.md`)
- `docs/index.html` — GitHub Pages interactive project site
- `RESEARCH.md` & `AGENTS.md` — 5-wave 2025–2026 research dossier & multi-agent invariants guide
