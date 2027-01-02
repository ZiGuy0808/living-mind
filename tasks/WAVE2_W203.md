# WAVE 2 · TRACK W203 — Zero-Bloat Harness Prompt & Tool-Schema Distillation Benchmark

**Worktree:** `/tmp/lm-wave2/w203`
**Branch:** `wave2/w203-harness-distill-bench`
**Python Venv:** `/Users/ziongreen/.gemini/antigravity/scratch/living-mind/.venv/bin/python`
**Shared Data Dir (READ-ONLY):** `LIVING_MIND_DATA=/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_qwen4`
**War-Room Chat:** `python3 /Users/ziongreen/.gemini/antigravity/scratch/living-mind/swarm/post_chat.py --sender W203 --topic <TOPIC> --msg "..."`

## Goal
Test a breakthrough hypothesis: DeepSeek Harness currently sends ~20K–24K tokens of static system prompt + tool definitions on every turn (burning 50–80s prefill). Since LoRAs take **0 context tokens**, we want to test distilling static harness rules & tool schemas into a `3.44 MB` INT8 LoRA (`dsh_harness_core`) and stripping the bloated static prompt down to a minimal ~1K-token dynamic wrapper!

## Hard Safety Rules
- **0.0 GB GPU ONLY:** Do NOT load any MLX model, do NOT touch live servers or `~/.dsh`.
- **Branch Isolation:** Commit ONLY to `wave2/w203-harness-distill-bench` and push `git push -u origin wave2/w203-harness-distill-bench`. NEVER touch `main`.
- **Privacy:** Never read `data_factory/frontier_logs/` or include personal paths/secrets. Derive tool schemas cleanly from `dsh-living-mind/src/index.ts` and standard OpenAI tool schemas in this repo.

## Owned Files
- `tools/build_harness_distill_deck.py` (new)
- `benchmarks/bench_harness_prompt_distill.py` (new)
- `tests/test_harness_distill.py` (new)

## Deliverables
1. **`tools/build_harness_distill_deck.py`:**
   - Extracts the static Living Mind / DeepSeek Harness tool schemas (`lm_route_lobes`, `lm_vault_search`, `lm_verify_quotes`, `lm_memorize`, `lm_manage_lobes`, `lm_run_sleep_study`, plus standard coding/read/edit/shell tools) and behavioral rules (when to call vs abstain, strict JSON argument formatting, never inventing tool names, verifying quotes before verbatim claims).
   - Generates a clean Context Distillation JSONL study deck (strictly disjoint from the 30 benchmark eval tasks!) with `--dry-run` support.
2. **`benchmarks/bench_harness_prompt_distill.py`:**
   - Builds a **30-task deterministic harness benchmark** testing:
     - Correct tool selection (10 tasks: route/vault/verify/memorize/manage/sleep)
     - Strict abstention on casual chat / non-tool prompts (8 tasks: `"hi"`, `"2+2"`, general explanation)
     - Valid JSON parameter schema compliance (6 tasks)
     - Behavioral rule adherence (6 tasks: don't run sleep study unless asked, don't leak sensitive paths, verify quotes)
   - Supports **3-way A/B/C comparison CLI** (`--eval-mode bloated_base|stripped_base|distilled_lora|compare_all`):
     - **A (`bloated_base`):** Frozen base + realistic full ~16K–20K-token bloated system prompt & verbose tool docs.
     - **B (`stripped_base`):** Frozen base + minimal ~300-token stripped prompt (no LoRA).
     - **C (`distilled_lora`):** Frozen base + minimal ~300-token stripped prompt + `dsh_harness_core` LoRA (0 extra context tokens!).
   - Tracks accuracy, JSON validity, abstention FPR, prompt token count reduction (`%`), and prefill/total latency.
   - Uses shared `OneModelGPULease` lazily (ONLY in non-dry-run mode, reading original `LIVING_MIND_DATA`).
   - Supports `--dry-run` (`0.0 GB` GPU) verifying all 30 tasks, deterministic graders, prompt token ratio (bloated vs stripped), and `0` overlap with `build_harness_distill_deck.py`.
3. **`tests/test_harness_distill.py` (0.0 GB GPU):**
   - Tests graders (perfect tool calls, wrong tool names, malformed JSON, false-positive tool call on `"hi"`), deck/benchmark disjointness, and `--dry-run` exit 0.

## Verification & Push
1. Run `PYTHONPATH=. /Users/ziongreen/.gemini/antigravity/scratch/living-mind/.venv/bin/python benchmarks/bench_harness_prompt_distill.py --dry-run` — exit 0.
2. Run `PYTHONPATH=. /Users/ziongreen/.gemini/antigravity/scratch/living-mind/.venv/bin/python -m pytest -q tests/` — ALL PASS.
3. Commit cleanly to `wave2/w203-harness-distill-bench` and run `git push -u origin wave2/w203-harness-distill-bench`.
4. Post `W203_DONE` with commit hash and test counts to `SHARED_CHAT.md`.
