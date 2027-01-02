# WAVE 1 SUMMARY — Durability, Full Logging & Next-Frontier Proof Pack

**Branch:** `wave1/durability-and-proof-pack`
**GPU usage:** `0.0 GB` (all tests, dry-runs and audits ran on CPU only; no MLX models loaded; no running `:8787`, `:8788`, `:8791` servers killed or restarted; no `~/.dsh/`, `~/Library/LaunchAgents/`, or `~/splash-m1-192-turbo` edits; `data_factory/frontier_logs/` excluded and never read).

## Track W101 — DeepSeek Durability, Vault-Guided Shard Precision & Full Structured Logging
- Files changed: `living_mind/router.py`, `living_mind/openai_gateway.py`, `living_mind/dsh_bridge.py`, `tests/test_router_and_gateway.py` (new).
- Added fail-safe CPU FTS5 vault shard helpers in `router.py` (`vault_shard_hit_counts`, `vault_guided_best_shard`, `factual_shard_family`, `sibling_factual_shards`).
- Added vault-guided tool-path factual-book shard collapse in `openai_gateway.py` (Isaiah 14 / Lucifer → `kjv_04_prophets`, Job → `kjv_03_wisdom`, Nehushtan / Hezekiah → `kjv_02_historical`), and structured turn logging to `live_execution.jsonl` for streaming/non-streaming/two-hat/hybrid paths with safe optional fields.
- Strengthened `_check_claims` in `dsh_bridge.py` so absolute claims such as “exactly five lines in the whole Bible” are flagged `UNSUPPORTED + ABSOLUTE CLAIM`; base-only vault behavior preserved.
- Added 14 CPU-only pytest tests covering base-only `"hi"`, Lucifer scripture wake, Paradise Lost guard, devil-memory-leak coding-only guard, Bible facts kjv-only guard, context stripping helpers, tool-path shard collapse, and quote/claim verification.
- Verified:
  - `PYTHONPATH=. LIVING_MIND_DATA=./data_qwen4 .venv/bin/python -m pytest -q tests/` → `14 passed in 2.06s`
  - `PYTHONPATH=. LIVING_MIND_DATA=./data_qwen4 .venv/bin/python benchmarks/bench_router_precision.py` → `VERDICT: coding_false_wakes=0/24 | domain_probes=10/10 | ALL PASS`
  - `python -m py_compile ...` → `COMPILE_OK`

## Track W102 — Single-Command Durable Lifecycle Launcher
- Files changed: `start.sh`, `tools/run_living_mind_gateway.py`.
- Added `./start.sh --all` (launches/reuses `:8787` Book Studio, `:8788` DSH Bridge, `:8791` OpenAI Gateway with `.pids/` tracking, waits for `/api/health` 200, prints URLs), `--status` (health + GPU status), and `--stop` (only tracked Living Mind PIDs verified against this repo).
- Added optional `--warmup` flag to `tools/run_living_mind_gateway.py` (off by default; pre-loads model via `LivingBrain.ensure_loaded()` when passed).
- Verified:
  - `bash -n start.sh` → OK
  - `.venv/bin/python -m py_compile tools/run_living_mind_gateway.py` → OK
  - `./start.sh --status` reported all 3 services HEALTHY without spawning/stopping anything or loading GPU.

## Track W103 — Publishable 13-Gram Train/Test Overlap Audit
- Files created: `benchmarks/audit_train_test_overlap.py`, `results/overlap_audit.json`, `results/OVERLAP_AUDIT.md`.
- Audited 60 local training sources / 1,575,178 tokens against 20 local benchmark question sets / 424 unique normalized questions. Excluded `data_factory/frontier_logs/` by resolved path (`frontier_logs files read: 0`).
- Result: 4/424 total questions with any 13-gram overlap (`4/310 = 1.29%` among questions with >=13 tokens); 0 normalized-question overlaps; 420/424 clean (99.06%); 6 external HuggingFace eval sets noted as not present locally.
- Verified: `PYTHONPATH=. .venv/bin/python benchmarks/audit_train_test_overlap.py --dry-run` → exit 0, JSON/Markdown validated.

## Track W104 — Codebase Architecture Benchmark Harness
- File created: `benchmarks/bench_codebase_arch.py`.
- Built a 30-question closed-book `living-mind` architecture benchmark covering file ownership, function/class definitions, ports/launcher, router rules, codec details, and trace schema, with deterministic regex/AST verifiers grounded in live source files.
- Includes `--dry-run` (CPU only, stdlib only, MLX not imported) and `--eval-mode base|lora|compare` ready for later GPU runs.
- Verified: `PYTHONPATH=. LIVING_MIND_DATA=./data_qwen4 .venv/bin/python benchmarks/bench_codebase_arch.py --dry-run` → `30/30 PASS`, exit 0.

## Track W105 — Per-Adapter Capacity Curve Harness
- File created: `benchmarks/bench_capacity_curve.py`.
- Built deterministic 10K / 50K / 200K / 800K word tier slicing from local KJV text (or `--book-path`), with non-overlapping held-out splits after `max(tier)+gap`, seeded continuation items, zero shared 12-grams with each tier's training slice, and `--eval-mode base|lora|compare`.
- `--dry-run` validates word counts, disjointness, JSON round-trip, Markdown rendering, and `mlx_not_imported`; writes no output files.
- Verified: `PYTHONPATH=. LIVING_MIND_DATA=./data_qwen4 .venv/bin/python benchmarks/bench_capacity_curve.py --dry-run` → all checks PASS, exit 0.

## Track W106 — Cross-Platform PyTorch/PEFT/CUDA Spec & Wave 2 Frontier Plan
- Files created: `docs/CUDA_PEFT_SPEC.md`, `results/WAVE1_NEXT_FRONTIER.md`.
- Documented implementation-ready tensor naming, per-channel INT8 unpack in PyTorch, PEFT/vLLM hot-swap hook, and One-Model-at-a-Time VRAM budgets for 12–24 GB NVIDIA GPUs, grounded in audited `cartridge_codec.py` / `brain.py` symbols and local lobe artifacts (INT8 unpack/repack validated on CPU with NumPy, zero byte diffs).
- Wrote prioritized Wave 2 plan: W104 Codebase LoRA, W105 Capacity Curve, W106 PyTorch/PEFT prototype, and re-baking study decks onto a new base model with rationale/resources/success criteria.

## Final Gate Results (Commander-run)
- `git status`: all owned track files present; no edits to forbidden paths; no frontier log reads (W103 audit monitoring reports 0).
- `PYTHONPATH=. LIVING_MIND_DATA=./data_qwen4 .venv/bin/python -m pytest -q tests/` → `14 passed`
- `PYTHONPATH=. LIVING_MIND_DATA=./data_qwen4 .venv/bin/python benchmarks/bench_router_precision.py` → `0/24` coding false wakes, `10/10` domain probes, ALL PASS
- `benchmarks/bench_codebase_arch.py --dry-run` → `30/30` PASS, exit 0
- `benchmarks/bench_capacity_curve.py --dry-run` → all checks PASS, exit 0
- `benchmarks/audit_train_test_overlap.py --dry-run` → exit 0, 4/424 overlap, 0 normalized overlap, 0 frontier_logs reads
- `.venv/bin/python -m py_compile living_mind/*.py *.py tools/*.py benchmarks/*.py tests/*.py` → `COMPILE_OK`
- No commits pushed to `main`; all work committed only to `wave1/durability-and-proof-pack`.
