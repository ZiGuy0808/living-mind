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
    """Configuration for an isolated SEAL + RLVR study run into a book's dedicated lobe."""

    fine_tune_type: str = "lora"  # "lora" (fast native 4-bit kernel) or "dora"
    rank: int = 16
    scale: float = 16.0  # alpha/r = 1.0 (stable on Qwen3.5 hybrid layers)
    dropout: float = 0.05
    num_layers: int = 16
    learning_rate: float = 9e-5
    batch_size: int = 1
    grad_accumulation_steps: int = 2
    max_seq_length: int = 640
    grad_checkpoint: bool = True  # Safe even when another large LLM shares Apple Silicon GPU
    initial_iters: int = 48
    max_rl_rounds: int = 3
    rl_iters_per_round: int = 22
    mastery_target: float = 0.99
    exam_questions: int = 8
    replay_ratio: float = 0.25
    # Target factual MLP memory + full-attention projections, skipping unstable GatedDeltaNet SSM decay gates
    keys: Optional[list[str]] = None

    def resolved_keys(self) -> list[str]:
        if self.keys is not None:
            return self.keys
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
