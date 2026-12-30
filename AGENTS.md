# AGENTS.md — Subagent Collaboration & Invariants Guide

Welcome to **Living Mind**. This file defines the core architectural invariants, module boundaries, and testing workflows so multiple agents/subagents can develop features in parallel without breaking the brain.

## Non-Negotiable Invariants
1. **Zero-Forgetting Isolation:** `StudyEngine` MUST NEVER modify base model weights or any lobe directory other than `data/lobes/<target_book_id>/`. Always strip adapters (`strip_adapter_layers`) after training.
2. **Clean Adapter Stripping:** `mlx_lm.tuner.utils.remove_lora_layers` only handles `LoRALinear`. Always use `living_mind.brain.strip_adapter_layers()`, which restores `LoRALinear`, `DoRALinear`, `LoRASwitchLinear`, `LoRAEmbedding`, and `DoRAEmbedding`.
3. **Exact Rank-Stack Synapse Mixing:** Multi-lobe blending in `LivingBrain.activate_lobes()` concatenates `lora_a` along `axis=1` and scales + concatenates `lora_b` along `axis=0` so $\Delta W = \sum \alpha_i (B_i A_i)$ is mathematically exact with zero cross-term interference.
4. **Honest Pure-Weights Evaluation:** Closed-Book Exam rounds in `StudyEngine._run_closed_book_exam()` MUST pass `0%` Vault context and test strictly the isolated lobe weights against unseen/verifiable facts.
5. **Qwen3.5 Hybrid Architecture Awareness:** `Qwen3.5-4B-MLX-4bit` mixes `GatedDeltaNet` linear-attention layers (3 per 4 layers) with full attention layers. Keep `keys` configurable and use conservative learning rates (`5e-5`–`1e-4` with warmup) to avoid gradient overshoot on SSM/linear-attention projections. Always keep training (`ChatDataset`) and inference (`format_chat_prompt(..., enable_thinking=False)`) aligned on Qwen3.5's chat template.

## Module Ownership Map (for Parallel Subagents)
| Module | Responsibility | Key Interfaces |
| :--- | :--- | :--- |
| `living_mind/vault.py` | Lossless Zstd storage, FTS5 + int8 vectors + Entity Graph, Quote Verifier | `ExactVault.ingest_book`, `search`, `verify_quotes` |
| `living_mind/router.py` | Sub-ms CPU routing, multi-lobe weight scoring | `GuardedLobeRouter.route` |
| `living_mind/brain.py` | MLX model lifecycle, hot-swap, Synapse Mixer, permanent Fuse | `LivingBrain.activate_lobes`, `generate_text`, `fuse_lobe_permanently` |
| `living_mind/study_engine.py` | SEAL self-edits, RLVR Closed-Book Exam loop, Dream Journal | `StudyEngine.start_study_async`, `run_study_sync`, `synthesize_dream` |
| `living_mind/server.py` & `static/` | FastAPI endpoints & Neural Lab UI | `/api/books/*`, `/api/chat`, `/api/study/*`, `/api/dreams/*` |
| `docs/` | GitHub Pages showcase site & live benchmark reports | `docs/index.html` |

## Roadmap Tracks Ready for Subagents
- **Track A (Training Optimization):** Cosine LR warmup + layer-key tuning for Qwen3.5 GatedDeltaNet + optional GRPO/RLVR reward optimization.
- **Track B (Chess Board Pathway):** Interactive `python-chess` board inside the UI testing Stage 0 (Base) vs. Stage 1 (After Reading Chess Book Lobe) vs. Stage 2 (Self-Play Tactical Micro-Lobe).
- **Track C (Doc-to-LoRA Hypernetwork Bridge):** Optional experimental SakanaAI `doc-to-lora` 1-second internalization benchmark alongside SEAL deep study.
- **Track D (Model Harness Portability):** Clean adapter interface for plugging Living Mind into external harnesses (e.g., Qwen 4 Vanguard / DeepSeek harness).

## Verification Commands
```bash
# Fast CPU-only Vault + Router + Quote Verifier smoke test
.venv/bin/python -c "from living_mind.vault import ExactVault; print('Vault OK')"

# Full Metal GPU Closed-Book SEAL + RLVR benchmark
.venv/bin/python benchmark_living_mind.py

# Launch local Neural Lab
.venv/bin/python run.py
```
