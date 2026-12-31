# Living Mind V4

**Plug-in `3.44 MB` INT8 neural cartridges ("lobes") + `1.04 MB` Rank-4 Critics + 509-Book Lossless World Knowledge Vault for Apple Silicon MLX — zero catastrophic forgetting.**

Instead of overwriting your base model every time it learns a textbook, codebase, or skill, Living Mind keeps the base model **100% frozen**. Every subject, skill, or critic mindset lives in its own isolated **`3.44 MB` INT8** (or **`1.04 MB` Rank-4**) LoRA cartridge asleep on SSD (`0 MB` RAM). When you ask a question, a **3-Layer 500-Cartridge CPU Router** (`0.054 ms` p50 at 500 cartridges, `0.0%` false wakeups on casual chat) wakes only the 1–3 cartridges you need and hot-swaps them in `~9 ms`.

---

## Verified Live Results (Apple M1 Max 64 GB · Qwen 4 35B-A3B 4-bit MLX)

All benchmarks measured locally on one Mac (`0` cloud teacher calls at inference, `0%` RAG, `0` tools unless noted, strictly 13-gram deduplicated against held-out exams).

### 1. V4 Core Engine & 500-Cartridge Scaling Upgrades
- **Per-Channel INT8 Cartridge Codec (`living_mind/cartridge_codec.py`)**: Shrinks Rank-16 cartridges **`12.76 MB → 3.44 MB` (`3.7×` smaller!)** and Rank-4 Critics to **`1.04 MB`** with **`0.71 ms` unpack** and **zero accuracy tax** (`academic_math_v2` `3.44 MB` INT8 matched FP16 V1 at exact **`70.0%`** on `MATH-500` L3–L5 while running `29%` faster).
- **3-Layer 500-Cartridge Router (`living_mind/router.py`, `benchmarks/bench_router_500.py`)**: Stage-0 Explicit Null/Casual Gate + Okapi BM25 + `M=8` Multi-Prototypes + Arrow–LoGo Spectral Signatures → **`100.0%` Recall@1**, **`100.0%` Recall@3**, **`0.0%` casual OOD false positives** (`"hi"`, `"good morning!"`, `"write a polite thank you email"`), **`0.054 ms` CPU p50 (`0.155 ms` p99)**, **`2.93 MB` RAM** at 500 cartridges!
- **Simultaneous Multi-Cartridge Composition**: Gram Variance-Preserving scaling + Fast Core-Space KnOTS+TIES (`6` cartridges merged in `1.2s` CPU).
- **World Knowledge Lossless Vault (`tools/build_world_knowledge_vault.py`)**: Streamed and Zstd-indexed **`509` full open textbooks & reference volumes** (`159` LibreTexts + `200` Pressbooks + `150` Wikimedia = **`1,650,271` words, `19,275` passages**) in **`74.09 MB`** on SSD (`~2.61M` total lossless words across `540+` books with KJV Bible + OpenStax).
- **Two-Hat Solver ⇄ Critic Mode (`living-mind-two-hat` on `:8791/v1`)**: Fast Solver → `9 ms` swap to `1.04 MB` INT8 Rank-4 Critic → Surgical Fix, wired directly into DeepSeek Harness alongside `living-mind-auto`, `living-mind-auto-rag`, and `living-mind-base`.

### 2. Wave 4 STaR Self-Play + Rationalized ORPO (`5 × 3.44 MB` INT8 · `175` Untouched `MMLU-Pro` Qs)
Trained via **STaR Self-Play + Rationalized On-Policy ORPO** (`pack_sequences=False`, real `<think>` chains, `5–7 min` per cartridge on M1 Max) — **5/5 verified wins, zero losses**:

| `3.44 MB` INT8 Cartridge (`35` untouched 10-opt Qs each) | Base Qwen 4 35B | Pure `3.44 MB` Cartridge (`0%` RAG) | Gain & Speedup |
| :--- | :---: | :---: | :--- |
| **`economics_star`** (`MMLU-Pro` Economics) | `42.9%` (`15/35`) | **`85.7%` (`30/35`)** | **`+42.8 pts` (`2.00×`) · `1.92×` faster** |
| **`computer_science_star`** (`MMLU-Pro` CS) | `48.6%` (`17/35`) | **`82.9%` (`29/35`)** | **`+34.3 pts` (`1.71×`) · `1.64×` faster** |
| **`psychology_neuroscience`** (`MMLU-Pro` Psych) | `45.7%` (`16/35`) | **`74.3%` (`26/35`)** | **`+28.6 pts` (`1.63×`) · `1.42×` faster** |
| **`engineering_star`** (`MMLU-Pro` Engineering) | `42.9%` (`15/35`) | **`60.0%` (`21/35`)** | **`+17.1 pts` (`1.40×`) · `1.62×` faster** |
| **`history_civilizations`** (`MMLU-Pro` History) | `48.6%` (`17/35`) | **`51.4%` (`18/35`)** | **`+2.8 pts` · `1.21×` faster** |
| **5-Subject STaR Average (`175` Qs · `17.2 MB` total)** | **`45.7%` (`80/175`)** | **`70.9%` (`124/175`)** | **`+25.1 pts` average · `1.53×` faster** |

### 3. Wave 1–3 Coding, Rank-4 Critics, Law, Medicine & College STEM (`3.44 MB` / `1.04 MB` INT8)

| Cartridge | Size / Rank | Untouched Held-Out Exam (`0%` RAG) | Base → Cartridge | Gain & Speedup |
| :--- | :---: | :--- | :---: | :--- |
| **`coding_python_algorithms`** | `3.44 MB` INT8 (`r=16`) | 24 unseen `KodCode` live `pytest` Pass@1 | **`20.8% → 45.8%`** | **`+25.0 pts` (`2.20×`) · `42%` faster** |
| **`critic_stem_steps`** | **`1.04 MB` INT8 (`r=4`)** | 40 balanced `Math-Shepherd` step-error audit | **`75.0%` (F1 `68.7`) → `85.0%` (F1 `85.0`)** | **`+16.3` F1 · `4.1×` faster** |
| **`critic_concise_reasoning`** | **`1.04 MB` INT8 (`r=4`)** | 36 unseen `Skywork-Reward` pairwise eval | **`75.0% → 77.8%`** | **`+2.8 pts` · `2.9×` faster** |
| **`academic_math_v2`** | `3.44 MB` INT8 (`r=16`) | 40 unseen `MATH-500` L3–L5 (SymPy) | **`45.0% → 70.0%`** | **`+25.0 pts` · `3.7×` smaller · `29%` faster** |
| **`law_legal_reasoning`** | `3.44 MB` INT8 (`r=16`) | 35 unseen `MMLU-Pro` Law (10-opt) | **`37.1% → 51.4%`** | **`+14.3 pts` · `2.5×` faster** |
| **`medicine_clinical`** | `3.44 MB` INT8 (`r=16`) | 35 unseen `MMLU-Pro` Health (10-opt) | **`34.3% → 42.9%`** | **`+8.6 pts` · `12%` faster** |
| **`academic_physics`** | `12.76 MB` FP16 (`r=16`) | 40 unseen `MMLU-Pro` Physics (10-opt) | **`35.0% → 77.5%`** | **`+42.5 pts` (`2.21×`) · `21%` faster** |
| **`academic_biology`** | `12.76 MB` FP16 (`r=16`) | 40 unseen `MMLU-Pro` Biology (10-opt) | **`42.5% → 75.0%`** *(77.5% w/ Vault)* | **`+32.5 pts` · `18%` faster** |
| **`academic_chemistry`** | `12.76 MB` FP16 (`r=16`) | 40 unseen `MMLU-Pro` Chemistry (10-opt) | **`27.5% → 52.5%`** | **`+25.0 pts` (`1.91×`) · `28%` faster** |

> **Honest Ablation & Mastery Gate:** Every cartridge is gated by held-out Before/After verification. During Wave 1–2, five experimental cartridges regressed (`coding_repo_debugging`, `stem_formal_logic`, `economics_finance`, `engineering_systems`, `academic_chemistry_v2`) because naive cross-example sequence packing without block-diagonal masks and bare `\boxed{}` targets without real `<think>` chains disrupt Qwen 4 thinking mode. All five were **automatically rejected and archived** by the Mastery Gate, and replacing bare targets with Wave 4 **STaR Rationalized `<think>` ORPO** (`pack_sequences=False`) flipped Economics from `-14.3 pts` to **`+42.8 pts`** (`85.7%`) and Engineering from `-11.4 pts` to **`+17.1 pts`** (`60.0%`).

### 4. Multi-Domain Memory, Creative Craft & `0.0%` Forgetting on the Exact Same Frozen Base

| Domain / Capability | Verified Live Result |
| :--- | :--- |
| **`0.0%` Catastrophic Forgetting Audit** | **`6/6 (100.0%)`** live hot-swap across legacy FP16 (`the_chronicles_of_aethelgard` `528 Hz`, `kjv_02_historical` Hezekiah/Nehushtan, `academic_physics` `γ=1.25`) and brand-new INT8 cartridges (`economics_star`, `critic_stem_steps`, `computer_science_star`) |
| **Full 66-Book King James Bible (`821,119` words)** | `100%` lossless Zstd Vault (`3.33×`, `~70 ms` HippoRAG 2 search) · 20 Hard Obscure KJV Trivia (`0%` RAG): **`70% → 90%`** (`95.6%` exact facts) across 6 isolated shards · **`80%` (`16/20`)** in **ONE KnOTS SVD Master Cartridge** (`896 ms` CPU) |
| **Unseen Book Closed-Book Mastery (`0%` RAG)** | **`0% → 100%`** (`5/5` on Qwen 4, `6/6` on Qwen 3.5-4B) with **`0.0%` forgetting** |
| **Unseen Games & Blender 5.1 3D (`6.39 MB`)** | Unseen Trapper's Timber Cabin **`15 → 90/100`** (`218` meshes, `.glb`/`.fbx`); Unseen Modern Glass Studio **`84/100`** zero-shot; Unseen Neon Asteroid Dodger (`90/100`) & Orbital Gravity Sling (`80/100`, `0` console errors) |
| **Stockfish Chess RLVR (`6.39 MB`)** | Thinking-Low (`200`-tok cap) tripled base solve rate (`4.2% → 12.5%`); Blunder-Only ORPO tripled legal moves **`29.2% → 87.5%`** |
| **Qwen 4 MoE MLX Gradient Fix (`shadow_forge.py`)** | `mx.stop_gradient(r * inject_attn)` fixed exploding Hyper-Connection gradients (`1,427,684 → 0.056`) at **`160–273 tok/s`** |
| **Native DeepSeek Harness Plugin (`dsh-living-mind`)** | Always-on `0.0 GB` GPU CPU bridge (`127.0.0.1:8788`), live cartridge OpenAI MLX Gateway (`127.0.0.1:8791/v1`) with prefix KV caching & Two-Hat Critic mode, 6 custom-icon tools, passive auto-memorize detector, and **Living Mind Hub** sidebar UI |

---

## Architecture

```text
                    ┌────────────────────────────────────────────────────────┐
   User Query ────▶ │   3-Layer 500-Cartridge CPU Router (0.054 ms p50)      │
                    │   Stage-0 Null Gate (0% Casual FP) · BM25 · M=8 Protos │
                    └────────────┬──────────────────────────────┬────────────┘
                                 │                              │
               ┌─────────────────▼──────────┐    ┌──────────────▼─────────────────────────┐
               │  100% LOSSLESS COLD VAULT  │    │  HOT GUARDED LOBE SLOT (MLX Metal GPU) │
               │  (SQLite + Zstd · 74 MB)   │    │  • Frozen Base (Qwen3.5-4B / Qwen4 MoE)│
               │  • 540+ Books (~2.61M wds) │    │  • Strict One-Model-at-a-Time GPU Lease│
               │  • FTS5 + int8 + HippoRAG2 │    │  • 0.7 ms INT8 Unpack + 9 ms Hot-Swap  │
               │  • Temporal Edges & Quotes │    │  • Two-Hat Society (Solver ⇄ 1MB Critic)│
               └────────────────────────────┘    └────────────────────▲───────────────────┘
                                                                      │ 9 ms swap
                                                 ┌────────────────────┴───────────────────┐
                                                 │  SLEEPING INT8 CARTRIDGES (0 MB RAM)   │
                                                 │  • STaR / STEM / Code: 3.44 MB each    │
                                                 │  • Rank-4 Critics:     1.04 MB each    │
                                                 │  • 66-Book Bible / KnOTS SVD Master    │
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

### Use Qwen 4 35B-A3B & Live Cartridge OpenAI Gateway (32–64 GB Macs)
```bash
export LIVING_MIND_MODEL="/path/to/your/qwen4-35b-a3b-mlx-4bit"
export LIVING_MIND_DATA="./data_qwen4"

# Start the 0.0 GB GPU CPU Bridge (:8788) & Live Cartridge MLX Gateway (:8791/v1)
PYTHONPATH=. .venv/bin/python -m living_mind.dsh_bridge &
PYTHONPATH=. .venv/bin/python tools/run_living_mind_gateway.py
```

### Reproduce Benchmarks
```bash
# 1. 500-Cartridge Router Stress Test (0.054 ms p50, 100% Recall@1, 0% OOD FPR)
PYTHONPATH=. .venv/bin/python benchmarks/bench_router_500.py

# 2. Wave 4 STaR Self-Play + Rationalized ORPO INT8 Cartridge Factory
PYTHONPATH=. .venv/bin/python tools/run_wave4_star_expansion.py

# 3. Build the 509-Book World Knowledge Lossless Vault (74 MB Zstd SQLite)
PYTHONPATH=. .venv/bin/python tools/build_world_knowledge_vault.py

# 4. 4-Subject College Academic STEM Mastery (Physics, Math, Chem, Bio)
PYTHONPATH=. .venv/bin/python tools/run_academic_college_mastery.py

# 5. Unseen Book Closed-Book Mastery (0% RAG)
.venv/bin/python benchmark_living_mind.py
```

---

## Project Layout

- `living_mind/cartridge_codec.py` — Per-channel INT8 cartridge packing (`3.44 MB` / `1.04 MB`, `0.71 ms` unpack), Arrow–LoGo Spectral Signatures, Gram Variance-Preserving scaling, Fast Core-Space KnOTS+TIES
- `living_mind/router.py` & `benchmarks/bench_router_500.py` — 3-Layer 500-Cartridge CPU Router (`0.054 ms` p50, Stage-0 Null Gate, Okapi BM25, `M=8` Multi-Prototypes)
- `living_mind/factory_trainer.py` & `tools/run_wave4_star_expansion.py` — STaR Self-Play + Rationalized On-Policy ORPO INT8 Cartridge Factory with Mastery Gate & 13-gram contamination guards
- `living_mind/vault.py` & `tools/build_world_knowledge_vault.py` — 100% lossless Zstd SQLite Vault (`540+` books, `~2.61M` words), Quad-Hybrid search (**FTS5 + int8 + Entity Graph + HippoRAG 2 PPR**), Temporal Edges, Quote Verifier
- `living_mind/brain.py` & `living_mind/openai_gateway.py` — MLX core, `~9 ms` hot-swapper, Exact Rank-Stack Synapse Mixer (Dense + MoE), OpenAI-compatible `:8791/v1` gateway with prefix KV caching & Two-Hat Critic mode
- `living_mind/study_engine.py`, `living_mind/academic_arena.py`, `living_mind/shadow_forge.py`, `living_mind/critic_forge.py`, `living_mind/iq_engine.py` — SEAL + DiSC + RLVR, OpenStax ORPO, Shadow-Build Craft ORPO, Execution-Grounded Critic distillation, Two-Hat Society
- `living_mind/dsh_bridge.py` & `dsh-living-mind/` — Always-on `0.0 GB` GPU CPU bridge (`127.0.0.1:8788`) and native DeepSeek Harness plugin + Hub UI
- `data_factory/` — Clean, reusable multi-branch datasets & scrubbed `lm_trace_v1` frontier engineering logs (`overnight_v4_engineering.jsonl`)
- `docs/index.html` — Interactive GitHub Pages showcase

---

## Security & Privacy

Living Mind runs **100% locally** (`127.0.0.1`-only servers, zero telemetry, gitignored secrets/weights, strict path-traversal & sensitive-directory guards on document ingestion and lobe deletion). See [SECURITY.md](SECURITY.md) and [LICENSE](LICENSE) (MIT).
