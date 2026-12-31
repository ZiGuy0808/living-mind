from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("LIVING_MIND_DATA", BASE_DIR / "data"))
LOBES_DIR = DATA_DIR / "lobes"
FUSED_DIR = DATA_DIR / "fused"
SCRATCH_DIR = DATA_DIR / "scratch"
VAULT_DB = DATA_DIR / "vault.db"
DREAMS_FILE = DATA_DIR / "dreams.json"
SAMPLE_BOOKS_DIR = BASE_DIR / "sample_books"

DEFAULT_MODEL_ID = os.environ.get(
    "LIVING_MIND_MODEL", "mlx-community/Qwen3.5-4B-MLX-4bit"
)
DEFAULT_EMBED_MODEL = os.environ.get(
    "LIVING_MIND_EMBED_MODEL", "BAAI/bge-small-en-v1.5"
)


@dataclass
class StudyConfig:
    """Configuration for an isolated SEAL + Context Distillation + RLVR study run."""

    fine_tune_type: str = "lora"  # Native 4-bit LoRA (DoRA dequantizes 4-bit & unsupported on MoE)
    rank: int = 24  # Orthogonal entity separation across mid+upper MoE layers (~7.55 MB INT8)
    scale: float = 1.6  # RSLoRA-calibrated (2.0 * sqrt(16/24) ≈ 1.63) prevents r=24 overshoot
    dropout: float = 0.04
    num_layers: int = 24  # Spans mid-to-upper factual MLP + 6 Full-Attn layers on 40L Qwen 4 MoE
    learning_rate: float = 1.2e-4  # LoRA+ calm A-matrix LR (lora_b gets 4x = 4.8e-4!)
    lora_plus_lambda: float = 4.0  # Hayou et al. ICML 2024: genuine dual-AdamW 4x B/A ratio
    rl_learning_rate: float = 2.5e-5  # Gentle surgical RLVR with missed-card oversampling (prevents val spikes)
    batch_size: int = 1
    grad_accumulation_steps: int = 2
    max_seq_length: int = 640
    grad_checkpoint: bool = True  # Co-resident GPU safe (even alongside Qwen 4 35B)
    initial_iters: int = 90
    max_rl_rounds: int = 2
    rl_iters_per_round: int = 35
    mastery_target: float = 0.99
    exam_questions: int = 12  # Auto-exam spans forward + reverse across every chapter (up to 12 Qs)
    replay_ratio: float = 0.20
    # Top-K Context Distillation (DiSC / OPCD) parameters
    use_context_distillation: bool = True
    distill_topk: int = 32
    distill_temp: float = 1.5
    distill_ce_weight: float = 0.85  # Exact entity CE + 0.15 JS-KL fluency anchor
    label_smoothing: float = 0.0
    grad_clip_norm: float = 1.0
    # Target factual MLP + full-attn projections (auto-detects MoE switch_mlp + shared_expert!)
    keys: Optional[list[str]] = None

    def resolved_keys(self, is_moe: bool = False) -> list[str]:
        if self.keys is not None:
            return self.keys
        if is_moe:
            # Qwen3.5 / Qwen4 35B-A3B MoE safe keys:
            # Adapts always-active `shared_expert` (100% of tokens, compact ~20 MB lobes, pure dense Metal GEMM!)
            # + full-attention `self_attn` (excludes 256-expert switch_mlp memory blowup, mlp.gate router, & linear_attn decay gates)
            return [
                "mlp.shared_expert.gate_proj",
                "mlp.shared_expert.up_proj",
                "mlp.shared_expert.down_proj",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
            ]
        # Dense Qwen3.5 hybrid safe keys (excludes unstable GatedDeltaNet in_proj_a/b decay gates)
        return [
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
        ]


def ensure_dirs() -> None:
    for d in (DATA_DIR, LOBES_DIR, FUSED_DIR, SCRATCH_DIR, SAMPLE_BOOKS_DIR):
        d.mkdir(parents=True, exist_ok=True)
