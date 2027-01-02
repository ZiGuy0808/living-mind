# WAVE 2 · TRACK W201 — Core Critic Bug Fixes (`brain.py`, `study_engine.py`, `cartridge_codec.py`)

**Worktree:** `/tmp/lm-wave2/w201`
**Branch:** `wave2/w201-core-critic-fixes`
**Python Venv:** `/Users/ziongreen/.gemini/antigravity/scratch/living-mind/.venv/bin/python`
**Shared Data Dir (READ-ONLY):** `LIVING_MIND_DATA=/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_qwen4`
**War-Room Chat:** `python3 /Users/ziongreen/.gemini/antigravity/scratch/living-mind/swarm/post_chat.py --sender W201 --topic <TOPIC> --msg "..."`

## Hard Safety Rules
- **0.0 GB GPU ONLY:** Do NOT load any MLX model, do NOT touch live `:8787/:8788/:8791` servers, do NOT touch `~/.dsh`.
- **Branch Isolation:** Commit ONLY to `wave2/w201-core-critic-fixes` and push `git push -u origin wave2/w201-core-critic-fixes`. NEVER touch `main`.
- **Privacy:** Never read `data_factory/frontier_logs/` or hardcode personal user paths/secrets in committed files.

## Owned Files
- `living_mind/brain.py`
- `living_mind/study_engine.py`
- `living_mind/cartridge_codec.py`
- `tests/test_wave2_core_fixes.py` (new)

## Exact Fixes Required
1. **`living_mind/brain.py` (`max_think_tokens` truncation cliff & `strip_thinking` bug):**
   - Inspect `generate_text` around `max_think_tokens` (`lines 380-430`).
   - Fix the `else:` branch where `"</think>" in part1` returned `raw_out = part1` and threw away the remaining `max_tokens - max_think_tokens` output tokens! If `</think>` closed in `part1` AND `part1` hit or came near `max_think_tokens` without finishing (or has trailing incomplete output), continue generating the remaining budget cleanly instead of returning a truncated answer.
   - Fix `keep_thinking` (`line ~424`): when `strip_thinking=True`, ALWAYS strip `<think>...</think>` from the returned text even when `enable_thinking=True`!
2. **`living_mind/brain.py` (strict key-match check on `load_weights`):**
   - Around `activate_lobes` / `load_weights(..., strict=False)` (`lines 220-250`), verify that loaded adapter tensor keys actually match model parameter keys (count matched keys vs `len(tensors)`). If `matched == 0` when `len(tensors) > 0`, raise a clear `RuntimeError` explaining the base-model / adapter layer-prefix mismatch instead of silently running the frozen base!
3. **`living_mind/study_engine.py` (remove silent 90% book truncation + strict held-out RLVR split):**
   - Inspect `lines 670-700` (24-chapter cap and 3,400-char chapter truncation) and `lines 890-920` (RLVR `_generate_targeted_weak_spot_notes`).
   - Add clean chunking over full chapters (configurable `max_chapters` / `max_chars_per_chapter` with full-book coverage by default instead of silently discarding >24 chapters or >3,400 chars per chapter, while keeping a sensible safe cap only if explicitly configured).
   - Split auto-generated exam items deterministically into `practice_exam` (used for RLVR missed-item drilling) and `held_out_eval` (strictly excluded from `_generate_targeted_weak_spot_notes` so RLVR NEVER trains on held-out test questions!).
4. **`living_mind/cartridge_codec.py` (`merge_cartridges_knots_ties_fast` key union):**
   - Around `line 338`, iterate over the **union** of LoRA keys across all loaded adapters (not only `first_tensors.keys()`) so merging a 16-layer and 24-layer adapter never silently drops layers 16–23.
5. **Unit Tests (`tests/test_wave2_core_fixes.py`, 0.0 GB GPU):**
   - Mock/unit-test all 4 fixes cleanly (including `strip_thinking=True` with `enable_thinking=True`, `</think>` closing near `max_think_tokens`, 0-matched-keys `RuntimeError`, RLVR held-out disjointness, full-chapter chunking without silent drop, and heterogeneous 16L+24L key-union merge).

## Verification & Push
1. Run `PYTHONPATH=. /Users/ziongreen/.gemini/antigravity/scratch/living-mind/.venv/bin/python -m pytest -q tests/` — ALL PASS.
2. Commit cleanly to `wave2/w201-core-critic-fixes` and run `git push -u origin wave2/w201-core-critic-fixes`.
3. Post `W201_DONE` with commit hash and test counts to `SHARED_CHAT.md` via `post_chat.py`.
