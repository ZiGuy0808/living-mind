# AGENTS.md — Subagent Collaboration & Invariants Guide (Living Mind V3)

Welcome to **Living Mind V3**. This file defines the non-negotiable architectural invariants, module boundaries, and verification commands so multiple agents/subagents can develop features in parallel without breaking the brain.

## Non-Negotiable Invariants
1. **Zero-Forgetting Isolation:** Training (`StudyEngine`, `ShadowBuildForge`, `CriticForge`) MUST NEVER modify base weights or any lobe directory other than `data/lobes/<target_id>/`. Always strip adapters via `living_mind.brain.strip_adapter_layers()`.
2. **Strict One-Model-at-a-Time GPU Lease:** Every GPU training or inference batch workflow MUST acquire `OneModelGPULease` (`living_mind/gpu_lease.py`, crash-safe `fcntl.flock`) and flush Metal cache cleanly on release.
3. **Never Commit Secrets:** `.env` (API keys) and `data/` (local DBs/lobes/forge runs) are strictly gitignored. Never print or commit keys.
4. **`mlx-lm` `scale` != PyTorch PEFT `alpha`:** `LoRALinear` applies `y + scale * z` raw without dividing by `rank`. Always use **`scale=2.0`** (`r=16` for Book Lobes, `r=8` for Skill/Critic Lobes) and conservative LRs (`4.5e-5`–`1e-4` with warmup).
5. **Qwen3.5 / Qwen4 Hybrid GatedDeltaNet Safety & Metal Speed:**
   - NEVER adapt `linear_attn.in_proj_a`/`in_proj_b` or MoE `mlp.gate` routers. Target `mlp.*` + `self_attn.*` (auto-switching to `switch_mlp` + `shared_expert` on MoE).
   - For long-context training (>1,000 tokens), always use `_run_frozen_bottom` + `_chunked_ce_and_logp` (`living_mind/shadow_forge.py`) so bottom frozen layers execute outside `value_and_grad` (watchdog-safe on macOS Metal, `~195 tok/s`, 18× lower logits RAM).
6. **Hard Monotonicity Rollback Guard:** Any local self-revision pass (`IQSocietyEngine`) MUST reject edits that decrease sandbox score or break `runtime_ok`.
7. **Honest Pure-Weights Evaluation:** Closed-Book Book Exams (`0%` RAG) and Shadow-Build AFTER evaluations (`0` Teacher calls at inference) MUST report exact verified numbers.

## V3 Module Ownership Map
| Module | Responsibility | Key Interfaces |
| :--- | :--- | :--- |
| `living_mind/vault.py` | Lossless Zstd storage, Quad-Hybrid Search (**FTS5 + int8 + Entity Graph + HippoRAG 2 PPR**), Temporal Edges, Multi-Hop Chains, Quote Verifier | `ExactVault.ingest_book`, `search`, `find_multihop_chains`, `invalidate_entity_edges`, `verify_quotes` |
| `living_mind/router.py` | CPU Guarded Lobe Router (`~5–8 ms`), X-Ray candidate table | `GuardedLobeRouter.route` |
| `living_mind/brain.py` | MLX model lifecycle, `10 ms` hot-swap, Exact Rank-Stack Synapse Mixer (2D Dense + 3D MoE), Weight X-Ray, Fuse | `LivingBrain.activate_lobes`, `generate_text`, `inspect_lobe_weights`, `fuse_lobe_permanently` |
| `living_mind/study_engine.py` | SEAL Focal/Bidirectional QA, DiSC Top-K JS-KL Context Distillation, Closed-Book RLVR Exam + Rollback, Dreams | `StudyEngine.run_study_sync`, `start_study_async`, `synthesize_dream` |
| `living_mind/shadow_forge.py` | Shadow-Build ORPO, 6-frame headless Node VM verifier, Metal-kernel chunked ORPO, Playable Arena | `ShadowBuildForge.run_flappy_forge_experiment`, `replay_orpo_from_saved_run`, `evaluate_game_html` |
| `living_mind/critic_forge.py` | Execution-Grounded DeepSeek Critic & Taste Distillation (`deepseek_critic.lobe`) | `CriticForge.harvest_and_train_critic_from_forge`, `critique_draft` |
| `living_mind/iq_engine.py` | `10 ms` Two-Hat Society + Hard Monotonicity Rollback Guard + Neuro-Symbolic Python Sandbox | `IQSocietyEngine.build_game_with_two_hat_society`, `solve_neuro_symbolic` |
| `living_mind/daemon.py` | Zero-Click `data/inbox/` watcher, durable SQLite WAL queue, CPU KnOTS low-rank SVD compressor | `AutonomousSleepDaemon`, `EpisodicForgeQueue`, `compress_lobes_knots_svd` |
| `living_mind/gpu_lease.py` | Crash-safe `fcntl.flock` strict One-Model-at-a-Time GPU Lease | `OneModelGPULease.acquire` |
| `living_mind/server.py` & `static/` | FastAPI server + Neural Lab & V3 Forge/IQ Dashboard | `/api/books/*`, `/api/chat`, `/api/daemon/*`, `/api/iq/*`, `/api/lobes/knots_compress`, `/api/forge/runs` |

## Verification Commands
```bash
# Compile-check all modules + verify all FastAPI endpoints
.venv/bin/python -m py_compile living_mind/*.py *.py

# Unseen Book Closed-Book Mastery benchmark (0% RAG)
.venv/bin/python benchmark_living_mind.py

# Launch Living Mind V3 UI (http://127.0.0.1:8787)
.venv/bin/python run.py
```
