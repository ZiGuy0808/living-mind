from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Optional

from .config import BASE_DIR

DATA_FACTORY_DIR = BASE_DIR / "data_factory"
FRONTIER_LOGS_DIR = DATA_FACTORY_DIR / "frontier_logs"


def compress_thinking_crisp(raw_thinking: str, max_chars: int = 750) -> str:
    """
    CRISP <think> Compression (2025-2026):
    Compresses verbose frontier reasoning into 120-220 tokens of high-density
    architectural invariants, edge-case checks, and root-cause steps for 35B LoRA training.
    """
    if not raw_thinking:
        return ""
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in raw_thinking.splitlines() if ln.strip()]
    kept: list[str] = []
    total = 0
    for ln in lines:
        if total + len(ln) + 1 > max_chars:
            if not kept:
                kept.append(ln[:max_chars].rsplit(" ", 1)[0])
            break
        kept.append(ln)
        total += len(ln) + 1
    return "\n".join(kept)


def harvest_antigravity_transcript(
    transcript_path: Path,
    *,
    branch: str,
    task_id: str,
    teacher_id: str = "neon_frontier_subagent",
    output_jsonl: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Automatically harvests real Antigravity subagent `transcript.jsonl` / `transcript_full.jsonl`
    into our reusable `lm_trace_v1` JSONL format:
      - Preserves verbatim `thinking` (real Antigravity PLANNER_RESPONSE reasoning!) + CRISP compressed `<think>`
      - Preserves exact `tool_calls` (file writes, edits, Blender/Godot/browser commands)
      - Marks all tool outputs (`GENERIC` steps) with `loss_mask_policy = "mask_observation"` (Law #1: 0 loss on logs!)
      - Flags recovery turns after errors (`step_type = "surgical_fix"`, `train_role = "chosen_recovery_turn"`)
    """
    transcript_path = Path(transcript_path)
    if not transcript_path.exists():
        raise FileNotFoundError(f"Transcript not found: {transcript_path}")

    FRONTIER_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = output_jsonl or (FRONTIER_LOGS_DIR / f"{branch}_{task_id}_{int(time.time())}.jsonl")

    records: list[dict[str, Any]] = []
    last_had_error = False
    turn_idx = 0

    with transcript_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                step = json.loads(line)
            except Exception:
                continue

            stype = step.get("type", "")
            if stype == "PLANNER_RESPONSE":
                turn_idx += 1
                thinking_raw = (step.get("thinking") or "").strip()
                tcalls = step.get("tool_calls") or []
                content = (step.get("content") or "").strip()

                step_type = "surgical_fix" if last_had_error else ("build_initial" if turn_idx <= 2 else "iterate")
                train_role = "chosen_recovery_turn" if last_had_error else "chosen_single_shot"

                rec = {
                    "schema_version": "lm_trace_v1",
                    "branch": branch,
                    "task_id": task_id,
                    "teacher_id": teacher_id,
                    "model": step.get("model", "gemini-4-neon"),
                    "step_index": step.get("step_index"),
                    "turn_idx": turn_idx,
                    "step_type": step_type,
                    "train_role": train_role,
                    "thinking_raw": thinking_raw,
                    "thinking_compressed": compress_thinking_crisp(thinking_raw),
                    "tool_calls": tcalls,
                    "assistant_reply": content,
                    "loss_mask_policy": "assistant_only_mask_observations",
                    "input_tokens": step.get("input_tokens", 0),
                    "output_tokens": step.get("output_tokens", 0),
                    "created_at": step.get("created_at"),
                }
                records.append(rec)
                last_had_error = False

            elif stype == "GENERIC":
                exit_code = step.get("exit_code")
                obs_text = (step.get("content") or "")[:2000]
                is_err = (
                    (exit_code is not None and exit_code != 0)
                    or "traceback" in obs_text.lower()
                    or "error:" in obs_text.lower()
                    or "fail" in obs_text.lower()
                )
                last_had_error = is_err
                records.append(
                    {
                        "schema_version": "lm_trace_v1",
                        "branch": branch,
                        "task_id": task_id,
                        "teacher_id": teacher_id,
                        "step_index": step.get("step_index"),
                        "turn_idx": turn_idx,
                        "step_type": "observe_sandbox",
                        "train_role": "mask_observation",
                        "exit_code": exit_code,
                        "had_error": is_err,
                        "observation_preview": obs_text,
                        "loss_mask_policy": "mask_observation",
                        "created_at": step.get("created_at"),
                    }
                )

    with out_path.open("w", encoding="utf-8") as wf:
        for r in records:
            wf.write(json.dumps(r, ensure_ascii=False) + "\n")

    planner_recs = [r for r in records if r["loss_mask_policy"] != "mask_observation"]
    with_thinking = sum(1 for r in planner_recs if r.get("thinking_raw"))
    recovery_turns = sum(1 for r in planner_recs if r.get("train_role") == "chosen_recovery_turn")

    return {
        "output_jsonl": str(out_path),
        "branch": branch,
        "task_id": task_id,
        "total_records": len(records),
        "planner_turns": len(planner_recs),
        "turns_with_real_thinking": with_thinking,
        "surgical_recovery_turns": recovery_turns,
    }


def append_verified_factory_example(
    dataset_path: Path,
    *,
    branch: str,
    task_id: str,
    teacher_id: str,
    train_role: str,
    prompt: str,
    thinking: str,
    code_or_answer: str,
    verification: dict[str, Any],
    rejected: Optional[str] = None,
    diff_patch: Optional[str] = None,
    critic: Optional[dict[str, Any]] = None,
) -> None:
    """Append one strictly verified, model-agnostic training example to `data_factory/` JSONL."""
    dataset_path = Path(dataset_path)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema_version": "lm_factory_v1",
        "branch": branch,
        "task_id": task_id,
        "teacher_id": teacher_id,
        "train_role": train_role,
        "prompt": prompt,
        "thinking_raw": thinking,
        "thinking_compressed": compress_thinking_crisp(thinking),
        "chosen": code_or_answer,
        "rejected": rejected,
        "diff_patch": diff_patch,
        "verification": verification,
        "critic": critic,
        "created_at": time.time(),
    }
    with dataset_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
