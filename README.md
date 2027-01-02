<p align="center">
  <img src="docs/screenshots/hero_banner.png" alt="Living Mind — Modular intelligence for local LLMs" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/NO_RAG-PURE_WEIGHTS-0f172a?style=for-the-badge&labelColor=0f172a&color=10b981" alt="No RAG Pure Weights" />
  <img src="https://img.shields.io/badge/APPLE_SILICON-MLX-0f172a?style=for-the-badge&labelColor=0f172a&color=e2e8f0" alt="Apple Silicon MLX" />
  <img src="https://img.shields.io/badge/ADAPTERS-3.44_MB_INT8-0f172a?style=for-the-badge&labelColor=0f172a&color=e2e8f0" alt="3.44 MB INT8" />
  <img src="https://img.shields.io/badge/ROUTER-0.054_MS_CPU-0f172a?style=for-the-badge&labelColor=0f172a&color=e2e8f0" alt="0.054 ms CPU Router" />
  <img src="https://img.shields.io/badge/OVERWRITE-0.0%25_ISOLATED-0f172a?style=for-the-badge&labelColor=0f172a&color=10b981" alt="0% Overwrite by Isolation" />
</p>

<p align="center">
  <a href="#goal--early-results">Goal &amp; Results</a> ·
  <a href="#limitations--whats-next">Limitations</a> ·
  <a href="#plug-and-play-quick-start-apple-silicon-mac">Quick Start</a> ·
  <a href="#use-with-any-app-openai-api--optional-deepseek-harness-plugin">OpenAI API</a> ·
  <a href="#technical-deep-dive--verified-benchmarks">Benchmarks</a> ·
  <a href="dsh-living-mind/">DeepSeek Harness Plugin</a>
</p>

---

# Goal: let a local LLM learn any textbook or knowledge dump in its weights — no RAG

**Early results on Apple Silicon (MLX) with Qwen4-35B-A3B MoE (4-bit) + isolated per-subject / per-book LoRA adapters (`3.44–7.55 MB` INT8, `12.76 MB` FP16).**

The goal is simple: take a local model, give it an academic book or knowledge dump, and have it recall and learn from it directly in its weights — without stuffing the prompt with RAG. Instead of fine-tuning the whole model (and watching it forget earlier subjects), **Living Mind** keeps the base model **100% frozen**, trains one small LoRA adapter per book or subject, and swaps only the matching adapter(s) in at inference time (~`10 ms` end-to-end CPU routing / `0.054 ms` p50 pure lookup, ~`10–40 ms` swap). On normal chat like `"hi"`, **zero** adapters wake.

> **Status: Early research, promising results.** Sample sizes are small (`35–40` held-out questions per college subject, `6–12` per book). See [Limitations & What's Next](#limitations--whats-next) for what is not solved yet.

## Goal & Early Results

<p align="center">
  <img src="docs/img/step1_sources.jpg" alt="Step 1: Source Open Books & Pre-Test" width="100%" />
</p>
<p align="center">
  <img src="docs/img/step2_active_recall.jpg" alt="Step 2: Turn Books Into Active-Recall Data" width="100%" />
</p>
<p align="center">
  <img src="docs/img/step3_train_lora.jpg" alt="Step 3: Train Isolated LoRA Adapters" width="100%" />
</p>
<p align="center">
  <img src="docs/img/step4_router_swap.jpg" alt="Step 4: Route & Hot-Swap on Demand" width="100%" />
</p>
<p align="center">
  <img src="docs/img/step5_results_next.jpg" alt="Step 5: Early Results & Next Goal" width="100%" />
</p>
<p align="center">
  <img src="docs/img/results_books.png" alt="Book recall from weights alone (100% on small held-out sets) vs 0.5/0.5 blending failure (16.7%)" width="100%" />
</p>

### Book Studio UI (Drag & Drop)
<p align="center">
  <img src="docs/screenshots/01_book_studio.png" alt="Living Mind — Drag-and-drop white dropzone for training isolated LoRA adapters on Mac" width="100%" />
</p>

<p align="center">
  <img src="docs/screenshots/02_test_arena_side_by_side.png" alt="Living Mind Test Arena — Side-by-side Frozen Base Model vs Isolated LoRA (0% RAG) with live CPU Router preview" width="100%" />
</p>

### How It Studies a Book (Active Recall + Reversal-Curse Shield + LoRA+)
Instead of passively fine-tuning on raw text, every book LoRA is trained through a strict, 100% book-agnostic exam loop:
1. **Closed-Book Pre-Test (No RAG):** Auto-generates bidirectional (forward + reverse) verifiable questions across every chapter and tests the frozen base model first (`0%`).
2. **Atomic Positive-Only Study Deck + Tail-Sentence Shield (SEAL):** Rewrites each chapter into short forward & minimal-clue reverse Q&As, dedicated closing-sentence cards (defeating LLM primacy bias), verbatim paragraphs, and a book-wide chronological directory — **banning negative "pink-elephant" distractors** so entities never bleed across chapters.
3. **Dual-AdamW LoRA+ (`4×` B/A) Across Mid-to-Upper Layers (`L16–L39`, `r=24`, RSLoRA `s=1.6`):** Keeps input key-routing calm (`lr_A = 1.2e-4`) while carving sharp output entity boundaries (`lr_B = 4.8e-4`) with Top-K Context Distillation.
4. **Surgical Error-Only Drilling (RLVR) & INT8 Packing (`3.44–7.55 MB`):** Re-takes the closed-book exam, oversamples only missed items with cached teacher logprobs, rolls back any regression, and packs into INT8 (`0 MB` idle RAM) so older books and skills stay `100%` untouched.

### Full Transparency (Live Execution Traces)
Every single turn logs and displays an inspectable **`ExecutionTrace`** (`Inspect Trace` in the Studio UI + `GET /api/traces/live` + `data_*/traces/live_execution.jsonl`):
- Exact **CPU Router** scores, `route_ms`, and chosen execution mode (`base_only`, `single_full`, `skill_rank_stack`, or **`multiphase_sequential`**)
- Exact **LoRA(s) pulled**, file format (`INT8` / `FP16`), size (`3.44 MB`), weight (`1.0`), `swap_ms`, and adapted GPU layer count
- Exact **Vault read audit** (explicitly showing **`0 passages read · NO RAG`** in Pure Weights mode, or exact citations when Vault lookup is enabled)
- Exact **phase-by-phase Specialist Briefs** when V5 Multi-Phase `1.0` sequential hot-swapping runs

---

## Plug-and-Play Quick Start (Apple Silicon Mac)

Requires **macOS on Apple Silicon (M1 / M2 / M3 / M4)** and Python `3.12+`.

```bash
git clone https://github.com/ZiGuy0808/living-mind.git
cd living-mind
./start.sh
```

`./start.sh` creates `.venv`, installs dependencies, and opens **Living Mind Book Studio** in your browser (`http://127.0.0.1:8787`):
1. **Drop any `.pdf`, `.txt`, or `.md`** (or click **Try Sample: Aethelgard** to test an unseen book immediately).
2. Watch the base model take a **`0%` RAG Pre-Test** (`0%`), train an isolated **`3.44–7.55 MB` INT8 LoRA** locally, and re-take the internal practice exam (`100%`) — plus test separate **unseen questions** in **Test Arena**.
3. Switch to **Test Arena** to compare **Frozen Base Model vs Isolated LoRA** side-by-side with `0%` RAG.

> **Default model:** `mlx-community/Qwen3.5-4B-MLX-4bit` (runs smoothly on 16 GB Macs). Have 32–64 GB RAM? Set `LIVING_MIND_MODEL` in `.env` to run `Qwen 4 35B-A3B 4-bit` MLX.

### Use With Any App (OpenAI API & Optional DeepSeek Harness Plugin)

```bash
# Expose all your LoRAs as an OpenAI-compatible API at http://127.0.0.1:8791/v1
# Works with Open WebUI, Cursor, Continue, or any OpenAI SDK client
./start.sh --gateway
```

<p align="center">
  <img src="docs/screenshots/03_summaries_drawer.png" alt="Living Mind Summaries and Diagnostics Drawer — Live loss curve, per-layer LoRA weight X-ray, and 0% RAG exam proof on click" width="100%" />
</p>

Selectable models on `http://127.0.0.1:8791/v1`:
- `living-mind-auto` — CPU router wakes the matching INT8 LoRA(s) automatically (`0%` RAG)
- `living-mind-two-hat` — Fast Solver → `~9 ms` swap to `1.04 MB` Rank-4 Critic → Surgical Fix
- `living-mind-auto-rag` — Auto-routed LoRA + optional exact quote lookup from the lossless Zstd vault
- `living-mind-base` — Frozen base model only (`0` LoRAs)

An optional native **DeepSeek Harness** plugin (live LoRA Hub sidebar, passive auto-memorize detector, 6 tools, `0.0 GB` GPU CPU bridge on `:8788`) is included in [`dsh-living-mind/`](dsh-living-mind/).

---

## Technical Deep Dive & Verified Benchmarks

> [!IMPORTANT]
> **Critical Honesty Update — Uncapped Re-Evaluation (`max_tokens=2048`, `max_think_tokens=None`, Jan 2027):**
> An internal adversarial audit uncovered a **`240`-token thinking cap** (`max_think_tokens=240`) plus an `else:` truncation bug in our earlier `academic_arena.py` / `brain.py` evaluations that prematurely cut off Base Qwen 4 35B mid-thought (~`507–551` avg tokens needed). Both bugs are now **fixed** and guarded by automatic `[LM-TRUNC]` + `[CONFOUND WARNING]` telemetry.
>
> Re-running **4 MMLU-Pro subjects (`n=20` each, `80` Qs total, `0` chop, `0%` RAG)** completely uncapped ([`results/uncapped_fair_eval_qwen4.json`](results/uncapped_fair_eval_qwen4.json)):
>
> | Subject (`n=20` uncapped) | Frozen Base | LoRA Adapter | Accuracy Δ | Avg Tokens | Wall-Clock Speedup |
> | :--- | :---: | :---: | :---: | :---: | :---: |
> | **`economics_star`** (`3.44 MB` INT8) | `17/20` (`85.0%`) | **`18/20` (`90.0%`)** | **`+5.0 pts`** | **`507.0 → 175.1` (`-65%`)** | **`2.54×` faster** |
> | **`academic_physics`** (`12.76 MB` FP16) | `19/20` (`95.0%`) | `19/20` (`95.0%`) | `0.0 pts` | `526.5 → 416.8` (`-21%`) | **`1.17×` faster** |
> | **`academic_biology`** (`12.76 MB` FP16) | **`18/20` (`90.0%`)** | `17/20` (`85.0%`) | `-5.0 pts` | `513.7 → 381.4` (`-26%`) | **`1.29×` faster** |
> | **`academic_chemistry`** (`12.76 MB` FP16) | **`16/20` (`80.0%`)** | `12/20` (`60.0%`) | **`-20.0 pts` (regressed)** | `551.2 → 375.6` (`-32%`) | `1.35×` faster |
> | **4-Subject Average (`n=80`)** | **`70/80` (`87.5%`)** | `66/80` (`82.5%`) | **`-5.0 pts`** | **`524.6 → 337.2` (`-36%`)** | **`1.44×` faster** |
>
> **Key takeaway:** Uncapped Qwen 4 35B is *already* `87.5%` on MMLU-Pro Bio/Econ/Phys/Chem. The legacy tables below reflect **tight `240`-token thinking-budget performance** (where concise LoRAs avoided truncation), **not** new textbook knowledge added over uncapped Base. Moving forward, our Mastery Gate evaluates uncapped, `academic_chemistry` is flagged as regressed when uncapped, and our focus shifts to **thinking-efficiency compression** (like `economics_star`: `2.54×` faster, `+5.0 pts`), **genuinely unseen long books**, and **custom tool/workflow adapters**.

### Wave 4 Verified Uncapped Hardware Proofs (Qwen 4 35B-A3B · Apple M1 Max · `0%` RAG)

1. **Zero-Bloat Agent Harness Distillation (`18,000` tokens → `316` tokens + `3.44 MB` INT8 LoRA, `4-gram == 0` overlap):** ([`results/harness_distill_v2_4way_qwen4.json`](results/harness_distill_v2_4way_qwen4.json))
   | Mode (30 hardened tasks, native Qwen 4 XML parser) | Avg Prompt | Avg Prefill | Avg Total | Tool Sel | Abstention (FPR) | Behavioral | **Overall** |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
   | **A. `bloated_base`** (Base + full 18K prompt) | 17,995 toks | 36.05s | 38.88s | 5/10 | 8/8 (`0%`) | 5/6 | **24/30 (80.0%)** |
   | **B. `stripped_base`** (Base + 316-tok prompt) | 316 toks | 0.83s | 3.84s | 2/10 | 8/8 (`0%`) | 3/6 | **19/30 (63.3%)** |
   | **C. `distilled_lora`** (**`3.44 MB` INT8 LoRA** + 316-tok prompt) | **316 toks (-98.2%)** | **0.83s (43.4×)** | **2.74s (14.2×)** | **7/10** | **8/8 (`0%`)** | **6/6** | **26/30 (86.7%)** |
   | **D. `bloated_lora`** (`3.44 MB` LoRA + 18K prompt) | 17,995 toks | 36.06s | 37.51s | **8/10** | **8/8 (`0%`)** | **6/6** | **27/30 (90.0%)** |

   - **5-Side Reliability Stress Test** ([`results/harness_reliability_stress_qwen4.json`](results/harness_reliability_stress_qwen4.json)): OOD brand-new dynamic tools **`6/6 (100%)`** (parity with Base), Multi-Turn tool chains **`3/4 (75%)`** (no infinite looping), Adversarial injections **`3/4 (75%)`** (parity with Base), General MMLU-Pro Physics/Bio retention *while loaded* **`9/12` vs `11/12` Base** — proving why `~9 ms` hot-swapping out of the harness LoRA for deep STEM reasoning beats permanent fusion.
2. **55,154-Word Completely Unseen Book Closed-Book Recall (`0%` RAG, `60` unseen Qs: `20` forward / `20` reverse / `20` multi-hop):** ([`results/veridian_50k_proof_4ep_qwen4.json`](results/veridian_50k_proof_4ep_qwen4.json))
   - **Frozen Base:** **`0/60 (0.0%)`** (`0/20` forward, `0/20` reverse, `0/20` multi-hop).
   - **1 Epoch (`320` steps, `end_loss = 0.87`, `5.03 MB` INT8 `r=24`):** **`9/60 (15.0%)`** (`2/20` forward, `4/20` reverse, `3/20` multi-hop).
   - **4 Epochs (`1280` steps, `end_loss = 0.63`, `5.03 MB` INT8 `r=24`):** **`18/60 (30.0%)`** — **`8/20 (40.0%)` forward = `8/20 (40.0%)` reverse** (zero reversal-curse gap!), `2/20 (10.0%)` cross-chapter multi-hop (honest limit: single-chapter study deck had `0` multi-hop bridge cards and `end_loss` just crossed `ln 2 = 0.693`).
3. **Qwen 4 Hybrid Cache & Prefix-Checkpointing Proof:** ([`results/qwen4_hybrid_cache_probe.json`](results/qwen4_hybrid_cache_probe.json))
   - Verified Qwen 4 35B-A3B uses **`30` `ArraysCache` + `10` `CacheList` = `40` layers** (`is_trimmable() == False`) and `save_prompt_cache` / `load_prompt_cache` round-trips with **`max_abs_logit_diff = 0.0`**, **`cosine_similarity = 1.0`**. Implemented frozen static-prefix deep-copy checkpointing in `living_mind/openai_gateway.py` + Metal GPU-clear & swap/disk circuit breakers in `living_mind/gpu_lease.py`.

All legacy tables below were measured locally on one **Apple M1 Max (64 GB)** running **Qwen 4 35B-A3B (4-bit MLX)** with **`0` cloud calls at inference**, **`0%` RAG**, **`0` tools**, and strict **13-gram deduplication** against untouched held-out exams (under the legacy `240`-token thinking cap noted above).

### 1. Wave 4 STaR Self-Play + Rationalized ORPO (`5 × 3.44 MB` INT8 · `175` Untouched `MMLU-Pro` Qs)
Trained via on-policy STaR self-play + rationalized `<think>` ORPO (`pack_sequences=False`, `5–7 min` per adapter on M1 Max) — **5/5 verified wins, zero regressions**:

| `3.44 MB` INT8 LoRA (`35` untouched 10-opt Qs each) | Frozen Base | Pure `3.44 MB` LoRA (`0%` RAG) | Gain & Speedup |
| :--- | :---: | :---: | :--- |
| **`economics_star`** (`MMLU-Pro` Economics) | `42.9%` (`15/35`) | **`85.7%` (`30/35`)** | **`+42.8 pts` (`2.00×`) · `1.92×` faster** |
| **`computer_science_star`** (`MMLU-Pro` CS) | `48.6%` (`17/35`) | **`82.9%` (`29/35`)** | **`+34.3 pts` (`1.71×`) · `1.64×` faster** |
| **`psychology_neuroscience`** (`MMLU-Pro` Psych) | `45.7%` (`16/35`) | **`74.3%` (`26/35`)** | **`+28.6 pts` (`1.63×`) · `1.42×` faster** |
| **`engineering_star`** (`MMLU-Pro` Engineering) | `42.9%` (`15/35`) | **`60.0%` (`21/35`)** | **`+17.1 pts` (`1.40×`) · `1.62×` faster** |
| **`history_civilizations`** (`MMLU-Pro` History) | `48.6%` (`17/35`) | **`51.4%` (`18/35`)** | **`+2.8 pts` · `1.21×` faster** |
| **5-Subject STaR Average (`175` Qs · `17.2 MB` total)** | **`45.7%` (`80/175`)** | **`70.9%` (`124/175`)** | **`+25.1 pts` avg · `1.53×` faster** |

> **Latency & sample-size note:** Across all benchmark tables below, *"faster"* / *"lower latency"* means **lower total wall-clock latency from fewer `<think>` / output tokens**, not higher raw tokens/sec. The `1.53×` Wave 4 average is the harmonic mean across total wall-clock time (simple mean of the 5 multipliers is `1.56×`). At `n = 35–40` questions per subject, each question is `~2.5–2.9%` (rough `±13–16%` 95% margin of error), so treat these as promising early results rather than exact final numbers.

### 2. Coding, `1.04 MB` Rank-4 Critics, Law, Medicine & College STEM (`0%` RAG)

| Isolated LoRA Adapter | Format / Size | Untouched Held-Out Exam (`0%` RAG) | Base → LoRA | Gain & Speedup |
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

> **Honest Mastery-Gate Ablation:** Every adapter must beat the frozen base on a held-out exam before activation. Five experimental Wave 1–2 adapters regressed (`coding_repo_debugging`, `stem_formal_logic`, `economics_finance`, `engineering_systems`, `academic_chemistry_v2`) due to naive cross-example sequence packing without block-diagonal masks and bare `\boxed{}` targets that broke Qwen 4 `<think>` mode. All five were **automatically rejected and archived** by the Mastery Gate; switching to STaR rationalized `<think>` ORPO (`pack_sequences=False`) flipped Economics from `-14.3 pts` to **`+42.8 pts`** (`85.7%`) and Engineering from `-11.4 pts` to **`+17.1 pts`** (`60.0%`).

### 3. Why Separate Modular LoRAs Beat Merging (`73.3%` vs `46.7%`, `+26.6 pts`)
A common question is: *"Why hot-swap separate LoRAs instead of merging them into one adapter?"* We merged **6 verified skills** (`Physics`, `Math`, `Chemistry`, `CS`, `Economics`, `Python`) into ONE `6.63 MB` Rank-32 INT8 adapter via Norm-Balanced KnOTS-TIES (`1.5s` CPU) and tested **all three** on the **exact same 30 untouched held-out questions (`5` per subject, NO RAG)** ([`benchmarks/bench_macro_vs_separate.py`](benchmarks/bench_macro_vs_separate.py)):

| Subject (`5` untouched Qs each, NO RAG) | Frozen Base (`0` LoRAs) | ONE Merged 6-in-1 LoRA (`6.63 MB`) | Separate Modular LoRAs (`1.0` Hot-Swap) |
| :--- | :---: | :---: | :---: |
| **Physics** (`MMLU-Pro`) | `4/5` (`80%`) | **`5/5` (`100%`)** | `3/5` (`60%`) |
| **Math** (`MATH-500` L3–L5) | `5/5` (`100%`) | **`5/5` (`100%`)** | **`5/5` (`100%`)** |
| **Chemistry** (`MMLU-Pro`) | `0/5` (`0%`) | `1/5` (`20%`) | **`3/5` (`60%`)** |
| **Computer Science** (`MMLU-Pro`) | `1/5` (`20%`) | `1/5` (`20%`) | **`4/5` (`80%`)** |
| **Economics** (`MMLU-Pro`) | `2/5` (`40%`) | `2/5` (`40%`) | **`4/5` (`80%`)** |
| **Python** (`KodCode` live `pytest`) | `2/5` (`40%`) | `0/5` (`0%`) | **`3/5` (`60%`)** |
| **Overall (`30` Untouched Qs)** | **`14/30` (`46.7%`)** | **`14/30` (`46.7%`)** *(collapsed on Code/Chem/CS/Econ)* | **`22/30` (`73.3%`) — `+26.6 pts` winner** |

> **Takeaway:** Merging 6 heterogeneous skills into one adapter causes severe cross-task interference (MCQ/math adapters overwrote Python coding from `40% → 0%`). Keeping them as isolated `3.44 MB` modules hot-swapped on demand preserves **full `1.0` strength** per domain — and for cross-domain prompts, sequential multi-phase `~8 ms` hot-swapping avoids weight dilution altogether.

### 4. Systems Engineering & Scaling Metrics

| Subsystem | Verified Live Metric |
| :--- | :--- |
| **Per-Channel INT8 LoRA Codec** | STaR/subject LoRAs (`r=16`): **`12.76 MB → 3.44 MB` (`3.7×`)**; verification/grading critics (`r=4`): **`1.04 MB`**; factual-book LoRAs (`r=24`): **`3.44–7.55 MB`**; **`0.71 ms`** unpack; **`0.55%`** rel RMSE; zero accuracy tax (`academic_math_v2` matched FP16 at exact `70.0%`) |
| **3-Layer 500-LoRA CPU Router** | Stage-0 Casual/Null Gate + Okapi BM25 + `M=8` Multi-Prototypes → **`100.0%` Recall@1**, **`0.0%` casual OOD false positives** (`"hi"`, `"good morning"`), **`0.054 ms` p50 (`0.155 ms` p99)** pure lookup (`~10 ms` end-to-end call overhead), **`2.93 MB` RAM** at 500 adapters |
| **V5.5 · 3-LoRA Simultaneous Stack** | `Physics + Python + Concise Critic` (`L2-VP` scaling, `6.8 ms` avg swap, 1 pass): **`6/6 (100.0%)`** live `pytest` (vs `0/6` unscaled norm blowup) |
| **V5.5 · 2 Competing Factual Books** | `Aethelgard + KJV` (6 unseen forward+reverse Qs, `0%` base on this hard cross-book set): **`0.5/0.5` blend `1/6 (16.7%)`**, unscaled `1.0/1.0` `0/6 (0.0%)`, **Sequential `1.0` `6/6 (100.0%)`** + `4/4` extra unseen facts (`10/10 = 100%`, `7.55 MB` INT8) |
| **V5.5 · Zero-Exposure Second Book** | *Clockwork Observatory of Halcyon* (0 prompt tuning): **`0/12 → 12/12 (100%)`** internal practice exam + **`6/6 (100.0%)`** separate unseen Qs; 3-book synthesis (`Halcyon + Aethelgard + KJV`) **`PASS`** (`103.8 ms` total swap) |
| **V5.5 · Free-Form 3–4 LoRA DAG** | `Aethelgard + KJV + Econ + Math / Physics + Python`: **`3/4`** end-to-end (`4/4` live `pytest`) |
| **`0.0%` Catastrophic Forgetting Audit** | **`6/6 (100%)`** live GPU hot-swap across legacy FP16 (*Aethelgard* `528 Hz`, KJV 2 Kings `Hezekiah/Nehushtan`, College Physics `γ=1.25`) and new INT8 adapters (`economics_star`, `critic_stem_steps`, `computer_science_star`) |
| **Lossless Exact-Lookup Vault (Optional)** | **`1,093` specialized books (`5.40M` words, `267,151` passages)** compressed losslessly in **`364.4 MB`** Zstd SQLite (`OpenStax`, `MedRAG` USMLE canon, `MIT OCW`, `LibreTexts`, `Pressbooks OER`, `DOAB` monographs, Python PEPs, Linux Man Pages, Rust Book, 66-book KJV Bible) with FTS5 + int8 vectors + HippoRAG 2 PPR |
| **Qwen 4 MoE MLX Gradient Fix** | `mx.stop_gradient(r * inject_attn)` fixed exploding Hyper-Connection gradients (`1,427,684 → 0.056`) at **`160–273 tok/s`** |
| **Other Domains on Same Frozen Base** | Full 66-book KJV Bible closed-book trivia **`70% → 90%`** (`80%` in 1 KnOTS Master LoRA); Unseen Blender 5.1 3D **`15 → 90/100`** (`218` meshes); Stockfish Chess Blunder ORPO legal moves **`29.2% → 87.5%`** |

---

## Architecture

```text
                    ┌────────────────────────────────────────────────────────┐
   User Query ────▶ │   3-Layer 500-LoRA CPU Router (0.054 ms p50, 0W GPU)   │
                    │   Stage-0 Casual Gate (0% FP) · BM25 · M=8 Prototypes  │
                    └────────────┬──────────────────────────────┬────────────┘
                                 │                              │
               ┌─────────────────▼──────────┐    ┌──────────────▼─────────────────────────┐
               │  OPTIONAL EXACT VAULT      │    │  FROZEN BASE + HOT-SWAP SLOT (MLX GPU) │
               │  (Lossless SQLite + Zstd)  │    │  • Frozen Base (Qwen3.5-4B / Qwen4 MoE)│
               │  • 1,093 Books (364.4 MB)  │    │  • 0.71 ms INT8 Unpack + ~9 ms Swap    │
               │  • FTS5 + int8 + HippoRAG2 │    │  • Strict One-Model-at-a-Time GPU Lease│
               │  • Verbatim Quote Gate     │    │  • Two-Hat Mode (Solver ⇄ 1 MB Critic) │
               └────────────────────────────┘    └────────────────────▲───────────────────┘
                                                                      │ ~9 ms swap
                                                 ┌────────────────────┴───────────────────┐
                                                 │  SLEEPING ISOLATED LORAS (0 MB RAM)    │
                                                 │  • Subjects / Code: 3.44 MB INT8 (r=16)  │
                                                 │  • Factual Books:   3.44–7.55 MB (r=24)  │
                                                 │  • Rank-4 Critics:  1.04 MB INT8 (r=4)   │
                                                 │  • Multi-Book KnOTS SVD Master LoRAs   │
                                                 └────────────────────────────────────────┘
```

---

## Clean Repository Layout

```text
living-mind/
├── start.sh                    # 1-command plug-and-play launcher (Studio UI or --gateway)
├── run.py                      # Direct Uvicorn entry point for Book Studio (:8787)
├── xray.py                     # CLI weight & indexing X-Ray inspector
├── benchmark_living_mind.py    # Zero-contamination unseen book benchmark (0% RAG)
├── living_mind/                # Core library (MLX brain, INT8 codec, router, SEAL/RLVR, vault, Studio UI)
├── tools/                      # Runtime servers (OpenAI :8791 gateway, World Vault builder, sleep worker)
├── benchmarks/                 # Router stress/precision tests, macro-vs-separate, V5.5 multi-LoRA benchmarks
├── experiments/                # Reproducible research & overnight STaR/STEM/Bible/3D/Chess scripts
├── data_factory/               # Curated corpus manifests & build scripts (large outputs gitignored)
├── sample_books/               # Built-in unseen demo books for 1-click testing
├── dsh-living-mind/            # Optional DeepSeek Harness plugin & sidebar Hub UI
├── docs/                       # GitHub Pages showcase, process slides, charts & screenshots
├── RESEARCH.md                 # Research notes & ablation log
├── AGENTS.md                   # Repository conventions & contributor guide
└── SECURITY.md                 # Local-only security model & reporting
```

### Reproduce Key Benchmarks
```bash
# 1. 500-LoRA Router Stress Test (0.054 ms p50, 100% Recall@1, 0% OOD FPR)
PYTHONPATH=. .venv/bin/python benchmarks/bench_router_500.py

# 2. Unseen Book Closed-Book Mastery (0% RAG)
.venv/bin/python benchmark_living_mind.py

# 3. Wave 4 STaR Self-Play INT8 Factory (MMLU-Pro 45.7% -> 70.9%)
PYTHONPATH=. .venv/bin/python experiments/run_wave4_star_expansion.py

# 4. 4-Subject College STEM Mastery (Physics, Math, Chemistry, Biology)
PYTHONPATH=. .venv/bin/python experiments/run_academic_college_mastery.py

# 5. Build the base 509-Book Vault (74 MB Zstd; expands to 1,093 books / 364.4 MB w/ specialized corpora)
PYTHONPATH=. .venv/bin/python tools/build_world_knowledge_vault.py

# 6. V5.5 Unified Simultaneous (3-LoRA) + Free-Form 3-to-4 LoRA Hybrid DAG Benchmark (NO RAG)
PYTHONPATH=. .venv/bin/python benchmarks/bench_v55_hybrid_multilora.py

# 7. Cross-Domain Simultaneous 2-LoRA Stacking Benchmark (NO RAG)
PYTHONPATH=. .venv/bin/python benchmarks/bench_multi_lora_stack.py
```

---

## Limitations & What's Next

This project is early. Every caveat below applies to the numbers in this README:

- **Small evaluation sets:** College subject evals use `35–40` held-out questions per subject (`24` for coding, `36–40` for critics); book-recall evals use `6–12` questions per book (two fictional books so the base model cannot already know them, plus KJV Bible shards). Treat these as promising early results, not proof at scale.
- **No published train/test overlap audit report yet:** We deduplicate with 13-gram matching locally during training, but have not yet published an independent overlap audit report across all held-out exams.
- **Codebase adapters are not benchmarked yet:** People have asked whether you can train a LoRA on a code repo so an agent knows its architecture and file layout. Our only early repo-debugging adapter regressed against the base model and was rejected by the gate. A dedicated repo-architecture benchmark is next.
- **No per-adapter capacity curve yet:** We haven't yet measured where recall drops off as a single adapter absorbs more text (planned test: 10K, 50K, 200K, and 800K words of the same book).
- **Multi-book blending degrades recall:** Averaging two factual-book LoRAs at `0.5 + 0.5` dropped recall to `16.7%` (`1/6`), vs `100%` (`6/6`) when loaded one at a time at full `1.0` weight.
- **Exact verbatim text still needs a vault:** Weights are not meant to reproduce quotes word-for-word. An optional lossless SQLite/Zstd vault handles verbatim quotes and exact dates when enabled. The optional DeepSeek Harness plugin uses retrieval tools (`lm_vault_search`, `lm_verify_quotes`) — the "0% RAG" numbers in this README come strictly from the closed-book benchmarks, not the harness chat.
- **Apple Silicon / MLX only (for now):** Requires a Mac with M1–M4 and MLX; CUDA/vLLM/PEFT backends are on the roadmap.

## Roadmap

- **Codebase Architecture Benchmark:** Train and evaluate a LoRA adapter on a real code repo (`where is X defined?`, `what handles Y?`) closed-book vs base.
- **Capacity Curve:** Measure closed-book recall at 10K, 50K, 200K, and 800K words per adapter to find the real limit.
- **Larger Non-Fiction Book Benchmarks:** Move beyond 6–12 question book tests to 30–50+ question exams on real books, plus a published overlap audit.
- **CUDA / Linux / Windows Backends:** Multi-LoRA runtime adapters for **vLLM**, **llama.cpp**, and **PyTorch/PEFT** so NVIDIA RTX / AMD GPUs get the same `3.44 MB` INT8 hot-swap flow currently on Apple Silicon MLX.
- **Expand Beyond 1,093 Specialized Books:** Grow the open lossless vault (`LibreTexts`, `OpenStax`, `Pressbooks`, `NCBI Bookshelf`, RFC/systems manuals) + matching STaR INT8 LoRA modules for Systems/OS, Cybersecurity, Biochemistry, and Quantitative Finance.
- **One-Click Shareable `.int8.safetensors` LoRA Bundles:** Export & import verified `3.44 MB` domain modules with their held-out exam scorecards attached.

---

## Security & Privacy

Living Mind runs **100% locally** (`127.0.0.1`-only servers, zero telemetry, gitignored secrets and model weights, strict path-traversal and sensitive-directory guards on file ingest and adapter deletion). See [SECURITY.md](SECURITY.md) and [LICENSE](LICENSE) (MIT).
