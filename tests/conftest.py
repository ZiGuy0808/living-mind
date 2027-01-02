"""Pytest session setup: auto-select ./data_qwen4 when LIVING_MIND_DATA is unset."""

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if not os.environ.get("LIVING_MIND_DATA") and (_REPO_ROOT / "data_qwen4").is_dir():
    os.environ["LIVING_MIND_DATA"] = str(_REPO_ROOT / "data_qwen4")
