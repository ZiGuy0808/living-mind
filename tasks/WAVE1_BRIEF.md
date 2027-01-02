# WAVE 1 BRIEF — Living Mind Durability, Full Logging & Next-Frontier Proof Pack

**Repo:** `/Users/ziongreen/.gemini/antigravity/scratch/living-mind`
**Working Branch:** Create and work ONLY on `wave1/durability-and-proof-pack` (branched from `main`).
**Python Venv:** `.venv/bin/python` (always run with `PYTHONPATH=. LIVING_MIND_DATA=./data_qwen4`).
**Shared War-Room Chat:** `swarm/SHARED_CHAT.md` (post via `python3 swarm/post_chat.py --sender <ID> --topic <TOPIC> --msg "..."`).
**Subagent Budget:** **MAX 8 SUBAGENTS TOTAL** (6 focused worker tracks + optional reviewer; strictly < 10!).

---

## HARD SAFETY & GATEKEEPER RULES (NON-NEGOTIABLE)
1. **ZERO GPU USAGE (`0.0 GB`):** Live DeepSeek Harness (`:8791`) currently holds Qwen 4 35B on the Apple M1 Max GPU. **DO NOT** load any MLX model, **DO NOT** run GPU training/inference, and **DO NOT** kill or restart running `:8787`, `:8788`, or `:8791` servers! Every test and script in Wave 1 must run on **CPU only (`0.0 GB` GPU)**.
2. **NO LIVE / PRODUCTION EDITS:** Do NOT touch `~/.dsh/`, `~/Library/LaunchAgents/`, `~/splash-m1-192-turbo`, or push to `origin/main`. Commit all work cleanly to branch `wave1/durability-and-proof-pack` only; Antigravity will review and merge.
3. **DO NOT REPEAT DEAD ENDS:**
   - Do NOT merge factual-book LoRAs at `0.5/0.5` (proven `16.7%` vs `100%` sequential).
   - Do NOT re-add `"devil"` to `STRONG_SCRIPTURE_CUES` in `living_mind/router.py` (it caused `"debug the devil of a memory leak in python"` to falsely wake KJV).
   - Do NOT search the vault in `dsh_bridge.py` when routing returns `base_only` (`active` and `pinned` empty).
4. **PRIVACY:** Never read or quote `data_factory/frontier_logs/`. Never hardcode user-specific absolute paths or secrets in committed files.
5. **EVIDENCE-ONLY:** Every track must pass syntax/unit tests (`pytest -q tests/` and `benchmarks/bench_router_precision.py`) before declaring done.

---

## NON-OVERLAPPING TRACKS (Assign 1 Subagent per Track — Max 8 Total)

### Track W101 — DeepSeek Durability, Vault-Guided Shard Precision & Full Structured Logging
- **Files owned:** `living_mind/router.py`, `living_mind/openai_gateway.py`, `living_mind/dsh_bridge.py`, `tests/test_router_and_gateway.py`
- **Deliverables:**
  1. **Vault-Guided Shard Tie-Breaker:** When multiple shards of the same multi-shard factual book wake (e.g., `kjv_01..kjv_06`) in the tool-calling collapse path (`openai_gateway.py`) or router, use fast CPU FTS5 hit counts from `ExactVault` (if available) to pick the shard that actually contains the queried verse/entity (e.g., `"Isaiah 14"` / `"Lucifer"` → `kjv_04_prophets`, `"Job"` → `kjv_03_wisdom`, `"Nehushtan"` / `"Hezekiah"` → `kjv_02_historical`) instead of an arbitrary score tie-break!
  2. **Full Structured Turn Logging:** Ensure every request through `openai_gateway.py` (both streaming and non-streaming) logs complete structured metadata to `live_execution.jsonl` (`query`, `routed_lobes`, `active_weights`, `swap_ms`, `prefill_toks`, `total_prompt_toks`, `kv_hit`, `gen_toks`, `tok_per_s`, `finish_reason`, `tool_calls_count`, `rag_hits`) cleanly without crashing if optional fields are missing.
  3. **Comprehensive Pytest Suite (`tests/test_router_and_gateway.py`):** 0.0 GB GPU tests covering:
     - `"hi"` → `base_only`, `0` lobes, `0` vault hits
     - `"who was lucifer"` → wakes `kjv_*`
     - `"explain the devil in paradise lost"` → `base_only` (non-scripture lit guard)
     - `"how do I debug the devil of a memory leak in python"` → `coding_python_algorithms` ONLY (no `kjv_*`)
     - `"Interesting facts about the Bible: longest and shortest verses, unusual characters"` → `kjv_*` ONLY (no `valdris_*`, no `coding_*`)
     - `_strip_harness_injection` / `_latest_user_query` stripping `<runtime-context>` and `<time-context>`
     - Tool-path factual-book collapse to single best shard `@ 1.0` (including Isaiah 14 → `kjv_04_prophets`!)
     - `verify_quotes` / `_check_claims` flagging `"exactly five lines in the whole Bible"` as `UNSUPPORTED + ABSOLUTE CLAIM`

### Track W102 — Single-Command Durable Lifecycle Launcher (`start.sh --all`)
- **Files owned:** `start.sh`, `tools/run_living_mind_gateway.py`
- **Deliverables:**
  1. Upgrade `start.sh` to support:
     - `./start.sh --all` — launches `:8787` (Book Studio, 0 GB GPU), `:8788` (DSH CPU Bridge), and `:8791` (OpenAI MLX Gateway) with PID files in `.pids/`, waits for `/api/health` HTTP 200 on all 3, and prints clean status URLs.
     - `./start.sh --status` — prints live health & GPU status of `:8787`, `:8788`, `:8791`.
     - `./start.sh --stop` — cleanly stops tracked Living Mind processes.
  2. Add optional `--warmup` flag to `tools/run_living_mind_gateway.py` (off by default, pre-loads the model on startup when passed so turn 1 has zero cold-load wait).
  3. Verify `bash -n start.sh` and `.venv/bin/python -m py_compile tools/run_living_mind_gateway.py`.

### Track W103 — Publishable 13-Gram Train/Test Overlap Audit (`benchmarks/audit_train_test_overlap.py`)
- **Files owned:** `benchmarks/audit_train_test_overlap.py`, `results/OVERLAP_AUDIT.md`, `results/overlap_audit.json`
- **Deliverables:**
  1. Build a clean, reusable CPU script that compares available training data manifests/decks in `data_factory/` (excluding `data_factory/frontier_logs/`) and `sample_books/` against held-out benchmark questions in `benchmarks/` and `experiments/`.
  2. Compute exact 13-gram and normalized-question overlap counts and write transparent, honest `results/overlap_audit.json` and `results/OVERLAP_AUDIT.md` (explicitly noting which datasets are present locally vs external HuggingFace evals).
  3. Run it cleanly on CPU and verify exit code 0.

### Track W104 — Codebase Architecture Benchmark Harness (`benchmarks/bench_codebase_arch.py`)
- **Files owned:** `benchmarks/bench_codebase_arch.py`
- **Deliverables:**
  1. Build a 30-question closed-book codebase architecture benchmark specifically targeting `living-mind` itself (file ownership, function/class definitions, port assignments, router rules, codec details, trace schema) — with exact deterministic regex/keyword verifiers grounded in the actual current codebase!
  2. Include a `--dry-run` mode (`0.0 GB` GPU) that verifies all 30 ground-truth answers against the live source files in `living_mind/` so every single question is 100% verified accurate!
  3. Include a `--eval-mode base|lora|compare` CLI ready for GPU execution later. Run `--dry-run` and verify `30/30` ground-truth self-checks pass.

### Track W105 — Per-Adapter Capacity Curve Harness (`benchmarks/bench_capacity_curve.py`)
- **Files owned:** `benchmarks/bench_capacity_curve.py`
- **Deliverables:**
  1. Build a clean, reproducible capacity-curve benchmark harness for `10K`, `50K`, `200K`, and `800K` word tiers (using a local long book such as the KJV vault text or any `--book-path`).
  2. Deterministically slice each tier, generate non-overlapping held-out evaluation splits per tier, and include `--dry-run` (`0.0 GB` GPU) to validate slicing, word counts, and JSON/Markdown report formatting.
  3. Run `--dry-run` and verify exit code 0.

### Track W106 — Cross-Platform PyTorch/PEFT/CUDA Spec & Wave 2 Frontier Plan
- **Files owned:** `docs/CUDA_PEFT_SPEC.md`, `results/WAVE1_NEXT_FRONTIER.md`
- **Deliverables:**
  1. Audit `living_mind/cartridge_codec.py` and `living_mind/brain.py` to write a concrete, implementation-ready `docs/CUDA_PEFT_SPEC.md` showing exact tensor naming, per-channel INT8 unpack in PyTorch, hot-swap hook for `peft`/`vLLM`, and One-Model-at-a-Time VRAM budget for 12–24 GB NVIDIA GPUs.
  2. Write `results/WAVE1_NEXT_FRONTIER.md` with prioritized Wave 2 GPU experiments (running W104 Codebase LoRA + W105 Capacity Curve + W106 PyTorch/PEFT prototype + Re-bake all study decks onto a new base model).

---

## COMPLETION CHECKLIST
Before exiting, the Wave 1 Commander MUST:
1. Run `PYTHONPATH=. LIVING_MIND_DATA=./data_qwen4 .venv/bin/python -m pytest -q tests/` — **ALL PASS**.
2. Run `PYTHONPATH=. LIVING_MIND_DATA=./data_qwen4 .venv/bin/python benchmarks/bench_router_precision.py` — **`0/24` coding false wakes, `10/10` domain probes ALL PASS**.
3. Run `--dry-run` on `benchmarks/bench_codebase_arch.py` (`30/30`), `benchmarks/bench_capacity_curve.py`, and `benchmarks/audit_train_test_overlap.py`.
4. Commit all work cleanly to branch `wave1/durability-and-proof-pack`.
5. Write `results/WAVE1_SUMMARY.md` summarizing every track, test output, and exact files changed, and post `WAVE_1_DONE` to `swarm/SHARED_CHAT.md`.
