#!/usr/bin/env python3
"""
Local Private Curator — Harvests Execution-Verified Engineering & Debugging Trajectories
from compact local Antigravity `transcript.jsonl` files into gitignored `data_factory/frontier_logs/`.

STRICT PRIVACY & DATA HYGIENE:
  1. Reads ONLY compact `transcript.jsonl` and IMMEDIATELY drops all `thinking`/`thought`/`reasoning` keys.
  2. Scrubs all `/Users/<username>` home paths -> `/workspace` and redacts API keys / tokens.
  3. Drops harness bookkeeping meta-tools (`update_focus`, `update_steps`, `manage_task`, `search_web`, etc.).
  4. Keeps ONLY code edit / write turns (`edit_file`, `write_file`) verified by a subsequent
     `run_command` returning `exit_code == 0` within <= 5 steps.
  5. Hard-mines ORPO recovery pairs (`broken edit -> non-zero error/traceback -> surgical fix -> exit_code == 0`).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional

from living_mind.config import BASE_DIR

BRAIN_ROOT = Path(os.environ.get("ANTIGRAVITY_BRAIN_DIR", Path.home() / ".gemini" / "antigravity" / "brain"))
OUT_PATH = BASE_DIR / "data_factory" / "frontier_logs" / "agentic_engineering_golden.jsonl"

# Curated 19 Gold + 2 Silver+ verified engineering session prefixes (excludes personal/noise/web-only runs)
GOLD_SESSION_PREFIXES = {
    "6e4061ba", "f74a16f8", "9499789e", "ea800217", "b3fadedb", "2ac9f166",
    "dab9f3ab", "de690cf6", "1439169c", "08208331", "3ec79844", "4aa636d8",
    "b3c8d8c2", "996b2bab", "7c2cc1f5", "94f52ae2", "fff00051", "20ebea86",
    "5a508c2b", "e383bc1a", "7d94ac1d",
}

CODE_EXTS = {
    ".py", ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".mm", ".metal",
    ".swift", ".ts", ".tsx", ".js", ".jsx", ".sh", ".bash", ".zsh",
    ".gd", ".rs", ".go", ".html", ".css", ".sql", ".json", ".toml", ".yaml", ".yml",
}

SECRET_PATTERNS = [
    re.compile(r"\b(?:sk-or-v1-|sk-[a-zA-Z0-9]{16,}|ghp_[a-zA-Z0-9]{20,}|gho_[a-zA-Z0-9]{20,}|AIza[0-9A-Za-z_-]{20,}|hf_[a-zA-Z0-9]{20,}|tvly-[a-zA-Z0-9_-]{16,})\b"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{20,}"),
    re.compile(r"((?:API_KEY|TOKEN|SECRET|PASSWORD)\s*[:=]\s*['\"]?)[^\s'\"`]{12,}", re.IGNORECASE),
]
HOME_PATH_RE = re.compile(r"(?:file://)?(?:/|\\/)Users(?:/|\\/)[^/\s\"'`,;:\]\)\<]+")


_OS_USER_RE = re.compile(re.escape(Path.home().name), re.IGNORECASE) if len(Path.home().name) >= 3 else None


def scrub_text(s: str) -> str:
    if not s:
        return ""
    out = HOME_PATH_RE.sub("/workspace", s)
    if _OS_USER_RE is not None:
        out = _OS_USER_RE.sub("dev", out)
    for pat in SECRET_PATTERNS:
        out = pat.sub(lambda m: (m.group(1) + "[REDACTED]") if m.lastindex else "[REDACTED]", out)
    return out


def trim_log(s: str, head_lines: int = 16, tail_lines: int = 32, max_chars: int = 1500) -> str:
    lines = scrub_text(s).splitlines()
    if len(lines) > head_lines + tail_lines:
        lines = lines[:head_lines] + ["... [truncated] ..."] + lines[-tail_lines:]
    res = "\n".join(lines).strip()
    if len(res) > max_chars:
        res = res[: max_chars // 2] + "\n... [truncated] ...\n" + res[-(max_chars // 2) :]
    return res


def parse_exit_code(step: dict[str, Any]) -> Optional[int]:
    ec = step.get("exit_code")
    if isinstance(ec, int):
        return ec
    txt = str(step.get("content") or "")
    m = re.search(r"Command exited with code (-?\d+)", txt)
    return int(m.group(1)) if m else None


def is_code_path(path_str: str) -> bool:
    if not path_str:
        return False
    p = Path(path_str)
    if p.suffix.lower() not in CODE_EXTS:
        return False
    low = path_str.lower()
    if any(skip in low for skip in (".system_generated", "node_modules", "/.venv/", "__pycache__", ".git/")):
        return False
    return True


def _unjson(v: Any) -> Any:
    """Compact transcript.jsonl sometimes double-encodes string/list arg values as JSON strings."""
    if isinstance(v, str) and len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] in "[{" and v[-1] in "]}")):
        try:
            return json.loads(v)
        except Exception:
            return v.strip('"')
    return v


def format_edit_patch(tc: dict[str, Any]) -> Optional[tuple[str, str]]:
    """Convert an `edit_file` or `write_file` tool call into a clean universal surgical patch."""
    name = str(tc.get("name") or tc.get("tool") or "").lower()
    args = tc.get("arguments") or tc.get("args") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return None
    if not isinstance(args, dict):
        return None

    path = str(_unjson(args.get("Path") or args.get("path") or "")).strip().strip('"')
    if not is_code_path(path):
        return None
    rel_name = Path(path).name

    if "edit_file" in name:
        edits = _unjson(args.get("Edits"))
        if not edits and args.get("Target") is not None:
            edits = [{"Target": _unjson(args.get("Target")), "Replacement": _unjson(args.get("Replacement", ""))}]
        if not isinstance(edits, list) or not edits:
            return None
        blocks = []
        for ed in edits[:4]:
            if not isinstance(ed, dict):
                continue
            tgt = scrub_text(str(_unjson(ed.get("Target") or "")))
            rep = scrub_text(str(_unjson(ed.get("Replacement") or "")))
            if not tgt or tgt == rep or len(tgt) + len(rep) > 3600:
                continue
            blocks.append(f"<<<<<<< SEARCH ({rel_name})\n{tgt}\n=======\n{rep}\n>>>>>>> REPLACE")
        if not blocks:
            return None
        return rel_name, "\n\n".join(blocks)

    if "write_file" in name:
        content = scrub_text(str(_unjson(args.get("Content") or "")))
        if not content or len(content) > 3600 or len(content) < 40:
            return None
        ext = Path(path).suffix.lstrip(".") or "txt"
        return rel_name, f"```{ext}\n# {rel_name}\n{content}\n```"

    return None


def curate_all(eval_ngrams: Optional[set[str]] = None) -> dict[str, Any]:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sft_records: list[dict[str, Any]] = []
    orpo_records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    session_stats: list[dict[str, Any]] = []

    if not BRAIN_ROOT.exists():
        return {"error": f"Brain root not found: {BRAIN_ROOT}"}

    for sess_dir in sorted(BRAIN_ROOT.iterdir()):
        prefix = sess_dir.name[:8]
        if prefix not in GOLD_SESSION_PREFIXES:
            continue
        tfile = sess_dir / ".system_generated" / "logs" / "transcript.jsonl"
        if not tfile.exists():
            continue

        # Load compact transcript, IMMEDIATELY stripping all thinking/thought/reasoning fields!
        steps: list[dict[str, Any]] = []
        with tfile.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                for k in ("thinking", "thought", "reasoning", "thinking_raw", "thinking_compressed"):
                    obj.pop(k, None)
                steps.append(obj)

        last_user_task = ""
        last_error_obs = ""
        last_failed_patch: Optional[tuple[str, str]] = None
        sess_sft = 0
        sess_orpo = 0

        for idx, st in enumerate(steps):
            stype = str(st.get("type") or "")
            if stype == "USER_INPUT":
                txt = scrub_text(str(st.get("content") or "")).strip()
                if len(txt) >= 12:
                    last_user_task = txt[:600]
                continue

            if stype == "GENERIC":
                ec = parse_exit_code(st)
                if ec is not None and ec != 0:
                    last_error_obs = trim_log(str(st.get("content") or ""))
                elif ec == 0:
                    last_error_obs = ""
                    last_failed_patch = None
                continue

            if stype != "PLANNER_RESPONSE":
                continue

            tcalls = st.get("tool_calls") or []
            patches: list[tuple[str, str]] = []
            for tc in tcalls:
                p = format_edit_patch(tc)
                if p:
                    patches.append(p)
            if not patches:
                continue

            # Look ahead <= 18 steps for a verified command exit_code == 0 (parallel edits emit multiple GENERIC steps!)
            verify_ec: Optional[int] = None
            verify_cmd_preview = ""
            verify_err_preview = ""
            for j in range(idx + 1, min(len(steps), idx + 19)):
                sj = steps[j]
                if sj.get("type") == "PLANNER_RESPONSE":
                    for tc2 in (sj.get("tool_calls") or []):
                        if "run_command" in str(tc2.get("name") or "").lower():
                            a2 = tc2.get("args") or tc2.get("arguments") or {}
                            if isinstance(a2, dict) and a2.get("CommandLine"):
                                verify_cmd_preview = scrub_text(str(_unjson(a2["CommandLine"])))[:180]
                elif sj.get("type") == "GENERIC":
                    ec = parse_exit_code(sj)
                    if ec is not None:
                        verify_ec = ec
                        if ec != 0:
                            verify_err_preview = trim_log(str(sj.get("content") or ""), max_chars=900)
                        break

            combined_patch = "\n\n".join(p_txt for _, p_txt in patches[:2])
            if len(combined_patch) > 4200:
                continue

            # If this edit FAILED verification, remember it as a hard-mined ORPO rejected candidate!
            if verify_ec is not None and verify_ec != 0:
                last_failed_patch = (patches[0][0], combined_patch)
                if verify_err_preview:
                    last_error_obs = verify_err_preview
                continue

            # Keep ONLY execution-verified edits (exit_code == 0 within <= 6 steps!)
            if verify_ec != 0:
                continue

            fname = patches[0][0]
            dedup_key = f"{fname}:{combined_patch[:240]}"
            if dedup_key in seen_hashes:
                continue
            seen_hashes.add(dedup_key)

            # Build clean, concise engineering prompt (task + error traceback if recovering from a failure)
            prompt_parts = [f"File: `{fname}`"]
            if last_user_task:
                prompt_parts.append(f"Goal: {last_user_task}")
            if last_error_obs:
                prompt_parts.append(f"Failing output / error:\n```\n{last_error_obs[:1100]}\n```")
            prompt_parts.append(
                "Provide a concise surgical fix (SEARCH/REPLACE or minimal corrected code) and the verification command."
            )
            user_prompt = "\n\n".join(prompt_parts)

            # Build crisp assistant target strictly from visible patch + verification command (0 private thinking!)
            visible_summary = scrub_text(str(st.get("content") or "")).strip()[:240]
            ans_parts = []
            if visible_summary and len(visible_summary) >= 15:
                ans_parts.append(visible_summary)
            ans_parts.append(combined_patch)
            if verify_cmd_preview:
                ans_parts.append(f"Verify:\n```bash\n{verify_cmd_preview}\n```")
            chosen_ans = "\n\n".join(ans_parts)

            # 13-gram decontamination against held-out benchmark if provided
            if eval_ngrams:
                from living_mind.factory_trainer import is_contaminated

                if is_contaminated(user_prompt + "\n" + chosen_ans, eval_ngrams):
                    continue

            sft_records.append(
                {
                    "kind": "sft",
                    "session": prefix,
                    "file": fname,
                    "is_recovery": bool(last_error_obs),
                    "prompt": user_prompt,
                    "chosen": chosen_ans,
                }
            )
            sess_sft += 1

            # If we recovered from a failed previous edit in the same debug arc, emit an ORPO pair!
            if last_failed_patch and last_failed_patch[1] != combined_patch:
                orpo_records.append(
                    {
                        "kind": "orpo",
                        "session": prefix,
                        "file": fname,
                        "prompt": user_prompt,
                        "chosen": chosen_ans,
                        "rejected": last_failed_patch[1],
                    }
                )
                sess_orpo += 1
                last_failed_patch = None

        session_stats.append({"session": prefix, "sft": sess_sft, "orpo": sess_orpo})

    all_records = sft_records + orpo_records
    with OUT_PATH.open("w", encoding="utf-8") as wf:
        for r in all_records:
            wf.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "output_jsonl": str(OUT_PATH),
        "sessions_scanned": len(session_stats),
        "sft_verified": len(sft_records),
        "sft_recovery": sum(1 for r in sft_records if r["is_recovery"]),
        "orpo_hard_pairs": len(orpo_records),
        "top_sessions": sorted(session_stats, key=lambda x: x["sft"], reverse=True)[:10],
    }


if __name__ == "__main__":
    summary = curate_all()
    print(json.dumps(summary, indent=2))
