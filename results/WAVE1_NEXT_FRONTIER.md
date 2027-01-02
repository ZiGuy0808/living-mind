# Wave 1 → Wave 2 Next-Frontier GPU Experiment Plan

**Track:** W106 (Wave 1 Durability & Proof Pack)
**Date:** 2026-01-01
**Branch:** `wave1/durability-and-proof-pack`
**Execution status:** Wave 1 was **CPU only (0.0 GB GPU)**. No experiment in this document was run in Wave 1. This document defines the prioritized Wave 2 GPU program, prerequisites, resource budgets, and success criteria.

## 1. Evidence Base and Non-Negotiable Constraints

### 1.1 What Wave 1 establishes

- **Code and artifact audit completed on CPU:** `living_mind/cartridge_codec.py`, `living_mind/brain.py`, `living_mind/config.py`, and `living_mind/gpu_lease.py` were audited; the resulting cross-platform specification is `docs/CUDA_PEFT_SPEC.md`.
- **Existing local cartridge inventory:** `data_qwen4/lobes/` contains 43 sealed lobe directories, all `fine_tune_type: "lora"`, with ranks `16` (24 lobes), `8` (12), `32` (4), `24` (1), and `4` (2). Stored format is either `adapters.int8.safetensors` (per-row INT8) or `adapters.safetensors` (FP16/FP32/BF16).
- **Existing Wave 1 CPU artifacts:** W101 (router/gateway + logging), W102 (`start.sh --all` lifecycle), W103 (13-gram train/test overlap audit), W104 (`benchmarks/bench_codebase_arch.py` 30-question harness), and W105 (`benchmarks/bench_capacity_curve.py` capacity harness) are the CPU foundation for the GPU experiments below.
- **Prior verified references from `README.md` (Apple M1 Max, MLX, Qwen4-35B-A3B 4-bit except where noted):**
  - Isolated `3.44 MB` INT8 r=16 subject LoRAs on `MMLU-Pro` unseen 35-question sets: average `45.7%` base → `70.9%` pure-weights (`0%` RAG), `+25.1 pts`.
  - `coding_python_algorithms` (`3.44 MB` INT8): `20.8% → 45.8%` on 24 unseen KodCode live-pytest tasks.
  - `critic_stem_steps` (`1.04 MB` INT8, r=4): `75.0% → 85.0%` on 40 balanced Math-Shepherd step audits.
  - Merging six heterogeneous skills into one `6.63 MB` adapter scored `14/30 (46.7%)` vs `22/30 (73.3%)` for separate modular LoRAs; two competing factual books at `0.5/0.5` scored `1/6 (16.7%)` vs `6/6 (100.0%)` sequential `1.0`.
  - Multi-LoRA `Physics + Python + Concise Critic` simultaneous L2-VP stack: `6/6 (100.0%)` vs `0/6` unscaled norm blowup.
  - Per-row INT8 codec measured `0.71 ms` unpack, `0.55%` relative RMSE, and `3.44 MB` for r=16 vs `12.76 MB` FP32.
- **Dead ends that Wave 2 must not repeat:**
  - Never merge factual-book LoRAs at `0.5/0.5`; use sequential isolated `1.0` phases.
  - Never re-add `"devil"` to `STRONG_SCRIPTURE_CUES` in `living_mind/router.py`.
  - Never search the vault in `dsh_bridge.py` when routing returns `base_only` with empty `active` and `pinned`.
- **Hardware and safety rules for Wave 2:**
  - Every GPU process must acquire `OneModelGPULease` (or its CUDA subclass `CudaOneModelLease` in `docs/CUDA_PEFT_SPEC.md`) before initializing a model or CUDA context.
  - One model at a time; unload serving before launching training; flush CUDA cache and record peak memory.
  - No edits to `~/.dsh/`, `~/Library/LaunchAgents/`, `~/splash-m1-192-turbo`, or `data_factory/frontier_logs/`.
  - Never commit keys, `.env`, `data/`, local model paths, or lobe weight files; all experiment outputs in `results/` must be reproducible from committed scripts and sanitized metadata.

### 1.2 Decision rule for base model choice

- **12–16 GB NVIDIA GPUs:** use a 4B-class 4-bit base (for example the `Qwen3.5-4B` class already used by `DEFAULT_MODEL_ID` / dense `StudyConfig.resolved_keys(is_moe=False)`) for all training, conversion, and smoke tests. Do not attempt Qwen4-35B-A3B on 12–16 GB; its 4-bit weights alone are estimated at roughly 19–22 GB.
- **24 GB NVIDIA GPUs:** 4B-class 4-bit or BF16 for training and development; Qwen4-35B-A3B 4-bit only for inference/evaluation if `nvidia-smi` and `cuda_memory_snapshot()` show at least 1 GB free after load with the target context length. Measure before committing long runs.
- **Apple Silicon MLX reference runs:** keep as the parity baseline; any CUDA number that disagrees with MLX beyond documented dtype tolerances must be investigated before claiming cross-platform portability.

---

## 2. Prioritized Wave 2 GPU Experiments

| Priority | Experiment | Primary Rationale | Primary Harness | Output |
| :---: | :--- | :--- | :--- | :--- |
| **P0-1** | W104 Codebase LoRA | Close the known gap that codebase adapters are not benchmarked; test whether a repo-architecture LoRA beats the frozen base closed-book | `benchmarks/bench_codebase_arch.py --eval-mode compare` | `results/WAVE2_CODEBASE_LORA.md` + JSON scorecard |
| **P0-2** | W105 Capacity Curve | Measure the real per-adapter recall ceiling at 10K, 50K, 200K, 800K words; replaces speculation with a published curve | `benchmarks/bench_capacity_curve.py` | `results/WAVE2_CAPACITY_CURVE.md` + JSON/curve data |
| **P0-3** | W106 PyTorch/PEFT prototype | Prove the `3.44 MB` INT8 hot-swap flow on NVIDIA/PyTorch/PEFT/vLLM using the conversion spec; enables NVIDIA users and future CUDA training | New `living_mind/cuda_peft_backend.py` guided by `docs/CUDA_PEFT_SPEC.md` | `results/WAVE2_CUDA_PEFT.md` + parity/VRAM JSON |
| **P1-4** | Re-bake all study decks onto a new base model | Prevent stale closed-book decks/exams from being reused across base-model changes; produce a clean, leakage-audited Wave 2 base-model dataset | New re-bake script + W103 overlap audit + W104/W105 harnesses | `results/WAVE2_REBAKE.md` + per-deck manifests/scorecards |

Ordering: run **W103 overlap audit and CPU tests first** in Wave 2 before any GPU training. Then run P0-1, P0-2, and P0-3 on 4B-class GPUs (one at a time under lease), using W104/W105 dry-run harnesses already verified in Wave 1. Run P1-4 after the new base model is selected and the W104/W105 evaluation paths are stable, so re-baked decks are measured consistently.

---

### P0-1 — W104 Codebase Architecture LoRA

**Question:** Can a single isolated LoRA adapter learn `living-mind`'s codebase architecture closed-book (`0%` RAG, no tools) and improve over the frozen base on the 30-question codebase benchmark?

**Why first:**
- The README records that codebase adapters are not benchmarked yet and that the only early repo-debugging adapter regressed and was rejected. W104 supplies a 30-question deterministic benchmark grounded in current source files.
- It is fast and small enough to validate the entire train → INT8 pack → benchmark → mastery-gate pipeline on NVIDIA hardware and on the existing MLX path.

**Prerequisites:**
1. `benchmarks/bench_codebase_arch.py --dry-run` reports `30/30` ground-truth checks against current source files.
2. W103 overlap audit (`benchmarks/audit_train_test_overlap.py`) confirms zero 13-gram overlap between codebase training examples and W104 held-out questions.
3. Build a deterministic training deck from actual tracked repository files (`living_mind/*.py`, `tools/*.py`, `AGENTS.md`, `README.md`, `benchmarks/` headers), with file-path scopes, class/function definitions, port ownership, router rules, codec details, and trace schema; hold out the 30 W104 questions and any near-duplicate lines.
4. Freeze base model and record base scores with `--eval-mode base` before training.
5. Acquire `OneModelGPULease` / `CudaOneModelLease` around the entire training run.

**Configuration:**
- Model: 4B-class 4-bit base for 12–16 GB GPUs; record exact model ID and quantization in the run JSON.
- Start with `StudyConfig`-aligned values for a repo-knowledge skill adapter: `rank=16`, `scale=2.0`, `num_layers=16` (or 24 if 24-layer adapter matches the chosen base), dense target keys `mlp.{gate,up,down}_proj` + `self_attn.{q,k,v,o}_proj`, dual-AdamW LoRA+ with conservative LRs (`~1.0e-4` overall, B-side multiplier `4×` or `4.0` lambda), gradient checkpointing, batch 1, sequence length `640–1400`.
- Train under the existing mastery gate: reject and archive if held-out score does not beat the frozen base.
- Pack with `save_cartridge_int8` (or `save_cartridge_int8_torch` once W106 lands) and extract `spectral_sig.npz`.

**Resource budget (estimates, to be replaced by measured values):**
- 12 GB GPU: base 4-bit `~2.5–3.0 GB`, trainable r=16 LoRA params `3.34M` (`~40 MB` FP32 optimizer/grad states), activations with checkpointing and batch 1 `~2–4 GB`; total `< 8 GB` at seq `640–1024`. Expected runtime on the order of **5–20 minutes** for a small repo deck (the MLX reference trains `3.44 MB` adapters in roughly `5–7 min` on M1 Max); record actual wall time and tok/s.
- 24 GB GPU: same run with more headroom; no second model resident.

**Success criteria (all must be recorded with exact numbers):**
1. Frozen base and LoRA scores on the identical 30 W104 questions, with exact regex/keyword verifier outputs and per-question CSV/JSON audit.
2. LoRA beats base by at least **+15 percentage points** (target **≥ +20 pts**) and does not regress any file-ownership/router/port/codec category; if the gate fails, archive honestly and report the negative result rather than tuning to the test.
3. `0%` RAG and zero tools at inference; training/test overlap report shows zero 13-gram overlap with W104 questions.
4. Sealed adapter is `adapters.int8.safetensors`, size reported, spectral signature extracted, and `LivingBrain.activate_lobes` or CUDA slot activates it in isolation with base behavior unchanged on unrelated router precision tests.
5. `benchmarks/bench_router_precision.py` still reports `0/24` coding false wakes and `10/10` domain probes.

**Risks and rollback:** Overfitting to file names instead of architecture; mitigate with held-out phrasing and category-balanced training cards. If recall remains near base, keep adapter unshipped and report failure; do not merge it with other code adapters.

---

### P0-2 — W105 Capacity Curve

**Question:** At what number of words does a single isolated factual LoRA stop recalling held-out facts closed-book, holding training protocol and rank constant?

**Why second:**
- README explicitly lacks a per-adapter capacity curve; the planned test is 10K, 50K, 200K, and 800K words of the same book.
- It provides the empirical basis for deciding when to shard a book into multiple `~3–8 MB` lobes like `kjv_01..kjv_06` vs one larger adapter, and whether higher rank is cost-effective.

**Prerequisites:**
1. `benchmarks/bench_capacity_curve.py --dry-run` exits `0`, validates deterministic tier slicing, non-overlapping held-out splits per tier, and JSON/Markdown report formatting.
2. Use one long book deterministically (default KJV vault text or explicit `--book-path`); verify word counts per tier and exact split boundaries in the run manifest.
3. W103 overlap audit verifies held-out evaluation questions are 13-gram-disjoint from training tiers.
4. Measure frozen-base baseline per tier on the same held-out sets before training; some base scores may already be high for well-known text (for example KJV); include them in every report.
5. Acquire GPU lease before each training job; serialize all four tiers (one model at a time), or train tiers sequentially in one process only if the base stays frozen and adapters are stripped between runs.

**Configuration:**
- Four tiers: `10K`, `50K`, `200K`, `800K` words.
- Primary arm: keep a fixed rank/scale across all tiers so the only variable is words (recommended start: `rank=24`, `scale=1.6`, `num_layers=24`, matching the factual-book `the_chronicles_of_aethelgard` precedent, or `rank=16`, `scale=2.0`, `num_layers=16` matching subject adapters; document the chosen arm before running).
- Optional secondary arm only after the primary curve exists: vary rank (`r=16` vs `r=24` or `r=32`) at the breakpoint tier to test whether capacity is rank-limited.
- Use the same closed-book exam protocol per tier, with exact mastery gate and rollback on regression; never blend two tiers at `0.5/0.5`.

**Resource budget (estimates):**
- 12 GB GPU: 4B-class 4-bit base; each tier uses batch 1 with gradient checkpointing and sequence length `640–1400`; optimizer states minimal (`~40 MB` for r=16, `~60 MB` for r=24). Expect the 10K tier to finish in minutes; 200K–800K tiers can take substantially longer (hours) depending on epochs/steps; set a hard wall-clock cap per tier and record tok/s.
- 24 GB GPU: same, with more context headroom; 35B 4-bit evaluation only if measured headroom is sufficient.
- Storage: four INT8 adapters `~3.4–7.6 MB` each plus JSON/Markdown reports; negligible compared with base weights.

**Success criteria:**
1. Complete four-point curve with exact verified numbers for base, LoRA, gain in points, adapter size MiB, training tokens/steps/time, and held-out question count per tier.
2. Deterministic reproducibility: fixed seeds, tier manifests, and split hashes recorded; re-running dry-run reproduces word counts and split boundaries exactly.
3. Explicitly identify the recall breakpoint (largest tier meeting the pre-registered threshold, for example `≥ +20 pts` or `≥ 70%` closed-book) and report whether rank or words is the limiting factor.
4. Any tier that regresses or fails mastery gate is reported as failed with no cherry-picking; no adapter is blended with another factual-book adapter at `0.5/0.5`.
5. Write machine-readable JSON and human-readable Markdown under `results/` with methodology and limitations.

---

### P0-3 — W106 PyTorch/PEFT Prototype (CUDA)

**Question:** Can the existing MLX `adapters.int8.safetensors` format be unpacked, converted, loaded, and hot-swapped in PyTorch/PEFT/vLLM on NVIDIA GPUs with exact scaling semantics and within 12–24 GB VRAM?

**Why third:**
- Current codebase is Apple Silicon / MLX only; README roadmap explicitly lists CUDA/vLLM/PEFT support.
- The format audit and conversion spec are complete in `docs/CUDA_PEFT_SPEC.md`; this is the implementation/proof step that unlocks NVIDIA users and future CUDA training.

**Prerequisites:**
1. Implement `living_mind/cuda_peft_codec.py` (or the chosen module) with `unpack_mlx_cartridge`, `load_cartridge_tensors_torch`, `save_cartridge_int8_torch`, and `convert_mlx_lobe_to_peft` exactly per `docs/CUDA_PEFT_SPEC.md`.
2. Implement the exact `MlxCompatLoraLinear` runtime slot (single lobe, rank stack up to K=4 / total rank ≤48, and CPU-normalized L2-VP weights via existing `orthogonal_gain_normalize`), plus the `CudaOneModelLease` subclass using the existing `GPU_LEASE_FILE` lock and state schema.
3. On CPU: convert all 43 lobes in `data_qwen4/lobes/` (FP16/FP32 and INT8) to PEFT directories; store in a gitignored cache. Validate unpack and pack round-trip byte-for-byte for INT8 lobes before touching the GPU.
4. Pin versions of `torch`, `peft`, `transformers`, `safetensors`, and `vllm` in the experiment environment and record them in the result JSON. Torch/PEFT/vLLM were absent from the Wave 1 `.venv`; this environment setup is a Wave 2 prerequisite.
5. Select a 4B-class 4-bit (or BF16) base that fits 12 GB; create a 12 GB run and, if available, a 24 GB run with Qwen4-35B-A3B 4-bit.

**Execution stages:**
1. **CPU conversion checks:** all 43 lobes convert; tensor count matches (`a_bases × 2`); no `.__q`/`.__s` keys leak; source scale folded into `lora_B`; `adapter_config.json` generated with `r`, `lora_alpha=r`, `target_modules`, and `layers_to_transform`.
2. **PyTorch/PEFT smoke (12 GB):** load base, bind converted lobe, compare one forward call against the MLX single-lobe path or numerical reference; run closed-book smoke prompts and record token agreement.
3. **Hot-swap tests:** base-only via `{}` returns `cache_hit: True` after stripping adapters; repeated same activation returns `cache_hit: True`; switch between r=4 critic, r=16 skill, and r=24 book adapters; measure swap_ms and peak VRAM via `cuda_memory_snapshot()`.
4. **Simultaneous rank-stack test:** activate two or three low-overlap skill adapters with exact `MlxCompatLoraLinear`; compare to sum of single-lobe deltas; verify `orthogonal_gain_normalize` weights are reused unchanged. If K≥5 or total rank >64, port `merge_cartridges_knots_ties_fast` using torch output dtype conversion (spec Section 5) and test r_cap=36.
5. **vLLM stage (if pinned vLLM supports all target modules on the chosen base):** start one engine with `enable_lora=True`, `max_loras=1`, `max_lora_rank=36`, explicit `gpu_memory_utilization`; load converted PEFT lobes; compare request output to PyTorch path; record memory and swap behavior. If vLLM skips any `mlp.shared_expert.*` or `self_attn.*` module, report exactly which modules failed and record the PyTorch slot as the working path.
6. **Optional 24 GB 35B check:** only if measured free VRAM after base load leaves ≥1 GB; test one adapter activation and short-context inference. Do not attempt if memory is insufficient.

**Resource budget:**
- 12 GB GPU: 4B-class 4-bit base `~2.5–3.0 GB`; converted adapter `≤15 MiB`; KV/activations `~6–8 GB` budget; expect conversion all 43 lobes on CPU in seconds to a few minutes, GPU smoke tests minutes, vLLM startup minutes.
- 24 GB GPU: 35B 4-bit base estimated `~19–22 GB`; leave `~2–4 GB` for KV/activations/CUDA context; use explicit memory limit and measure before long runs.
- No second model process; one lease holder per GPU.

**Success criteria:**
1. INT8 unpack and pack round-trip byte-identical to existing `adapters.int8.safetensors` on the tested lobes; PEFT binding key set exact; rank/shape assertions are all green.
2. PyTorch/PEFT single-lobe outputs match MLX reference within documented BF16/FP16 tolerance (target relative logit difference `< 2e-2` in BF16 and exact greedy token match on the smoke prompt set).
3. Hot-swap works without stale modules across r=4/16/24 adapters; `swap_ms` measured and reported; `base_only` and cache-hit behavior matches `LivingBrain.activate_lobes` contract.
4. Peak VRAM stays within the 12 GB or 24 GB budget with at least `1 GB` free after generation; memory snapshots recorded in JSON.
5. The prototype is documented as an opt-in backend; the existing MLX path is untouched and all Wave 1 CPU tests remain green.

**Risks and mitigations:** HF model module paths may not match MLX keys (`model.layers.*` vs `language_model.model.layers.*`); fail fast if target modules are missing. PEFT `layers_to_transform` or `target_modules` suffix matching may differ by version; assert exact LoRA key count and no extra initialized adapters. vLLM MoE LoRA support may be incomplete; record supported targets and keep PyTorch slot fallback. BF16 is unavailable on some older GPUs; switch to FP16 and record dtype.

---

### P1-4 — Re-bake All Study Decks onto a New Base Model

**Question:** If Wave 2 moves training/evaluation to a new base model (for example a newer Qwen release, or a different 4B/35B checkpoint), do all existing study decks, exam items, and adapters remain valid, leakage-free, and honestly measured?

**Why now:**
- The repository currently mixes decks/adapters trained on the older dense 4B base (`data/lobes/`, keys `language_model.model.layers.*`) and the `data_qwen4` 35B-A3B base (`model.layers.*`, 43 lobes). The W104/W105 harnesses and W106 converter need a single, explicit base-model manifest.
- Closed-book pre-tests, mastery gates, and teacher logprobs are base-model-dependent; reusing decks without re-baking hides base-model drift and can create misleading before/after numbers.

**Prerequisites:**
1. W103 overlap audit script and report are green for all source books and held-out benchmarks.
2. Inventory every study deck and source book used by `study_engine.py`, `factory_trainer.py`, `experiments/`, and `benchmarks/`; map each existing adapter in `data_qwen4/lobes/` (43) and legacy `data/lobes/` to its source and base.
3. Choose the new base model and record license, tokenizer, layer count, hidden/intermediate dimensions, MoE/dense flag, quantization, and VRAM fit. Do not overwrite `data_qwen4` or legacy `data`; write to a new `data_<new_base>/` directory selected by `LIVING_MIND_DATA`.
4. Run frozen-base baselines for every W104/W105/W103 target benchmark on the new base before training; save exact outputs.
5. Lock evaluation prompts and seeds; keep held-out questions outside the training deck and enforce 13-gram dedup.

**Work breakdown:**
1. **Deck re-bake:** For each source book/deck, regenerate closed-book pre-test questions, atomic positive-only study cards, closing-sentence cards, chronological directory cards, and held-out splits using the new tokenizer/model; deterministic seeds and manifests.
2. **Base pre-test:** Score the new base closed-book (`0%` RAG) on every deck's held-out split; archive per-question outputs.
3. **Adapter decision:** For each domain/book, either retrain a fresh isolated adapter (`StudyConfig` / `factory_trainer` keys matching dense or MoE new base) or explicitly mark it as not migrated. Retrain when base pre-test is below mastery target or when architecture keys changed (for example dense `mlp.*` vs MoE `mlp.shared_expert.*`).
4. **Seal and verify:** Pack to `adapters.int8.safetensors`, extract `spectral_sig.npz`, validate `LivingBrain.activate_lobes` and W106 converter on the new prefix (`model.layers.*` or `language_model.model.layers.*`), and run router precision tests.
5. **Report:** Publish old-base vs new-base base scores, new-base adapter scores, gains, adapter sizes, overlap-audit results, and explicit list of adapters not retrained.

**Resource budget (estimates):**
- 4B-class new base on 12–24 GB: training each isolated LoRA in minutes to low hours depending on deck size; plan a batch of adapter retrains sequentially under GPU lease; use new `data_<new_base>` disk space for decks/manifests (text/JSON only; adapters `~1–8 MB` each).
- 35B new base on 24 GB: evaluate base first; training many adapters on 24 GB may exceed comfortable headroom; if measured peak exceeds budget, restrict training to 4B class or a larger GPU and document.
- Re-bake should not require loading more than one base model at a time; keep old adapters on disk read-only.

**Success criteria:**
1. Every active study deck has a new-base manifest with source file hashes, word/token counts, seed, held-out split IDs, and base pre-test score; no old-base score is silently reused.
2. W103 overlap audit reports zero 13-gram overlap for every re-baked held-out set; report explicitly notes any external datasets not present locally.
3. Every migrated adapter passes the mastery gate with exact verified numbers; every failed or skipped adapter is listed with reason and is not claimed as available.
4. W104/W105/W106 harnesses and `benchmarks/bench_router_precision.py` are green on the new base; `0/24` coding false wakes and `10/10` domain probes remain intact.
5. Outputs saved under `results/` with exact commands, model IDs, package versions, and removal of user-specific paths from committed artifacts.

---

## 3. Wave 2 Sequencing, Budgets, and Go/No-Go Gates

### 3.1 Sequence

1. **CPU gate (all platforms):** Wave 1 `pytest -q tests/`, `benchmarks/bench_router_precision.py`, W103 audit, W104 `--dry-run` (`30/30`), W105 `--dry-run` exit `0`.
2. **W106 CPU conversion gate:** implement codec/converter; convert all 43 lobes; meet byte-identical pack/unpack and PEFT key coverage tests before any GPU use.
3. **GPU gate 1 (12 GB):** W106 4B PyTorch/PEFT single-lobe and hot-swap smoke under lease; record VRAM and parity.
4. **GPU gate 2 (12 GB):** W104 Codebase LoRA train/eval under lease on 4B-class base; check mastery gate and overlap.
5. **GPU gate 3 (12 GB):** W105 capacity curve tiers under lease on 4B-class base; evaluate as tiers complete.
6. **GPU gate 4 (24 GB or sufficiently measured 24 GB):** W106 optional 35B 4-bit adapter eval and new-base baseline; only if memory headroom passes.
7. **Consolidation:** P1-4 re-bake after new base selection and stable harnesses; publish consolidated Wave 2 report.

### 3.2 Resource summary table (planning estimates)

| Experiment | Recommended GPU | Model footprint plan | Expected adapter/output | Estimated wall time | Hard gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| W106 conversion | CPU (0.0 GB GPU) | no model load | 43 PEFT dirs + tests | seconds to minutes | byte-identical INT8 round-trip |
| W106 PyTorch/PEFT smoke | 12 GB | 4B 4-bit base `~2.5–3.0 GB` | ≤15 MiB active adapter | minutes | token/logit parity + VRAM headroom |
| W104 Codebase LoRA | 12 GB | 4B 4-bit base + LoRA train | `~3.4–7.6 MB` INT8 | ~5–20 min per run (estimate; measure) | `≥ +15 pts` target, no category regression |
| W105 Capacity Curve | 12 GB | 4B 4-bit base, 4 sequential tiers | 4 adapters `~3.4–7.6 MB` each | minutes to hours (tier-dependent; measure) | 4 complete deterministic tiers |
| W106 vLLM smoke | 12 GB | 4B 4-bit vLLM `max_loras=1` | pre-converted PEFT dirs | minutes per startup | all target modules mapped |
| W106 24 GB 35B eval | 24 GB | Qwen4-35B-A3B 4-bit `~19–22 GB` | active adapter ≤15 MiB | minutes, only if ≥1 GB free | no OOM, measured VRAM report |
| P1-4 Re-bake | 12–24 GB | new base one at a time | manifests + retrained adapters | hours to days depending on adapter count | complete manifests + overlap audit green |

### 3.3 Measurement and logging requirements

Every Wave 2 GPU run must write a JSON result file containing:

```json
{
  "experiment": "w104_codebase_lora",
  "git_commit": "<commit hash>",
  "base_model_id": "<sanitized model id>",
  "base_quantization": "4bit",
  "gpu_name": "<from torch.cuda.get_device_name or nvidia-smi>",
  "gpu_total_mb": 12288,
  "peak_allocated_mb": 0.0,
  "packages": {"torch": "<version>", "peft": "<version>", "transformers": "<version>", "safetensors": "<version>", "vllm": "<version or absent>"},
  "lease_holder": "w104_codebase_lora",
  "seeds": [42],
  "commands": ["<exact command>"],
  "scores": {"base": 0.0, "lora": 0.0, "gain_pts": 0.0, "n_questions": 30},
  "adapter": {"format": "int8_per_channel", "rank": 16, "size_mb": 0.0},
  "verification": {"overlap_13gram": 0, "tests": "all green", "router_precision": "0/24 false wakes, 10/10 probes"}
}
```

Record real measured numbers only; do not copy placeholders into committed results. Log per-question verifier details so negative or ambiguous results can be audited.

### 3.4 What not to do in Wave 2

- Do not run two base models or a server plus a trainer on one GPU.
- Do not merge competing factual-book adapters at `0.5/0.5`; use sequential `1.0` phases or an explicitly evaluated single merged master.
- Do not skip the overlap audit before reporting mastery gains.
- Do not edit `~/.dsh/`, launch agents, `data_factory/frontier_logs/`, or production service files.
- Do not overwrite existing `data/` or `data_qwen4/` adapters; re-bake into a new `data_<new_base>/` directory and keep legacy artifacts read-only.
- Do not claim CUDA/PEFT compatibility until the byte-identical conversion test, parity test, and VRAM measurement have all produced real recorded output.
