# Living Mind V3 — Reusable Verified Data Factory (`data_factory/`)

This folder holds our **model-agnostic, execution-verified reusable datasets, generator scripts, and harvested Frontier Subagent reasoning traces** so any local MLX model (`Qwen3.5-4B`, `Qwen4-35B-A3B`, or future models) can train isolated `6–13 MB` lobes at **\$0 re-generation cost** with **0.0% catastrophic forgetting**.

---

## Core Design Rules (Zero Garbage-In)

1. **Surprise-Gated (Failure-Only) Distillation:** Always run the base model FIRST on diagnostics (`tools/run_qwen4_stage0_diagnostics.py`). Only harvest and train on actual blunders, crashes, and blind spots — never waste tokens teaching a 35B model what it already knows.
2. **Real Deterministic Oracles Only:**
   - **Blender 5.1 AAA 3D Assets (`living_mind/blender_verifier.py`):** Every script runs live via `/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python <script>` and must emit `LM_METRIC {...}` with zero tracebacks, high-detail `bmesh` triangles, multi-material Principled BSDF PBR shaders, passing `--probe` capsule/headroom checks, and verified binary `.glb` + `.fbx` exports + rendered review PNGs.
   - **Chess (`living_mind/chess_arena.py`):** Every move is scored against **Stockfish 19** using the exact Lichess Win% logistic curve (`ΔW > 18%` = Blunder).
   - **Interactive HTML5/WebGL Games (`living_mind/shadow_forge.py`):** Verified by our hardened **93-frame Play + Restart + DOM-ID + `Number.isFinite()` + Frame-Motion Node VM harness** plus live Chromium play-testing.
3. **Antigravity Frontier Subagent Harvesting (`living_mind/transcript_harvester.py`):**
   - Reads real Antigravity subagent `transcript.jsonl` / `transcript_full.jsonl` files, extracts the real `"thinking"` field (compressed via CRISP to 120–220 tokens) + exact `"tool_calls"`, masks all tool outputs (`loss_mask=0`), and tags surgical bug-fix turns (`chosen_recovery_turn`) separately from single-shot wins (`chosen_single_shot`).
4. **Cross-Style Diversity:** Gaming/3D lobes intentionally mix **Medieval Timber Cabins & Workshops + Modern Glass Skyscrapers/Interiors + Sci-Fi Consoles/Modules + Articulated Procedural IK Humans** so Qwen 4 learns universal Blender 5.1 engineering craft rather than one aesthetic style.

---

## Directory Layout

- `data_factory/gaming_aaa/neon_gold/` — Frontier Neon subagent Blender 5.1 AAA structure, modern architecture, & human biomechanics IK scripts + verified renders
- `data_factory/gaming_aaa/deepseek_props/` — DeepSeek-V4.1-Flash verified modular Blender 5.1 interior props (Medieval + Modern + Sci-Fi) + `deepseek_props_verified.jsonl`
- `data_factory/frontier_logs/` — Harvested `lm_trace_v1` JSONL reasoning + tool-call + recovery traces from Antigravity Neon subagents
- `data_factory/chess/` — Stratified Lichess puzzles (`puzzles_train.json`, `puzzles_eval_heldout.json`, `puzzles_eval_24.json`), Lichess ECO openings, Qwen 4 harvested Stockfish blunders, and Critic calibration pairs
- `data_factory/knowledge/` — Structured architecture playbooks & lossless Vault source documents

## How to Reproduce or Extend

```bash
# 1. Generate & live-verify DeepSeek modular Blender 5.1 props (~$0.02 total)
PYTHONPATH=. .venv/bin/python tools/build_deepseek_props.py

# 2. Run Base Qwen 4 35B Stage 0 Diagnostics (Blender Cabin + Stockfish Chess)
PYTHONPATH=. LIVING_MIND_DATA=data_qwen4 LIVING_MIND_MODEL=/Users/ziongreen/splash-models/unbound-mlx-4bit \
  .venv/bin/python tools/run_qwen4_stage0_diagnostics.py

# 3. Harvest any Antigravity subagent transcript into lm_trace_v1 JSONL
PYTHONPATH=. .venv/bin/python -c "
from pathlib import Path
from living_mind.transcript_harvester import harvest_antigravity_transcript
print(harvest_antigravity_transcript(Path('<transcript.jsonl>'), branch='gaming_aaa', task_id='neon_aaa_batch'))
"
```
