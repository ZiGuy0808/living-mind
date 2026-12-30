from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from .brain import LivingBrain
from .config import LOBES_DIR
from .critic_forge import CriticForge
from .gpu_lease import OneModelGPULease
from .shadow_forge import AGENT_GAME_SYSTEM_PROMPT, call_teacher_api, evaluate_game_html
from .vault import ExactVault


def run_python_symbolic_sandbox(code: str, timeout_s: float = 5.0) -> dict[str, Any]:
    """
    Wave 4 IQ Multiplier #1 — Neuro-Symbolic Python Execution Sandbox:
    Runs generated verification/math/logic Python code locally (with exact stdout/stderr capture)
    so small models offload arithmetic, algebra, & constraint checking to deterministic execution!
    """
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tmp = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return {
            "ok": proc.returncode == 0,
            "stdout": (proc.stdout or "").strip()[:1200],
            "stderr": (proc.stderr or "").strip()[:800],
            "returncode": proc.returncode,
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "stdout": "", "stderr": f"Timed out after {timeout_s}s", "returncode": -1}
    finally:
        tmp.unlink(missing_ok=True)


class IQSocietyEngine:
    """
    Wave 4 IQ Multipliers — Zero Extra GPU RAM on Apple Silicon:
      1. `10 ms` Role-Specialized Lobe Society (`solver_lobe` Best-of-N -> Sandbox Verifier ->
         `10 ms` fresh-context swap to `deepseek_critic.lobe` -> surgical minimal-edit revision +
         Hard Sandbox Monotonicity Rollback Guard -> Smart Escalation to DeepSeek-V4.1-Flash!)
      2. Neuro-Symbolic Python/Math Solver Loop (rStar2-Agent / ReTool style:
         interleaves short reasoning with real Python execution & stderr self-correction!)
    """

    def __init__(self, vault: ExactVault, brain: LivingBrain):
        self.vault = vault
        self.brain = brain
        self.critic = CriticForge(vault, brain)
        self.gpu_lease = OneModelGPULease()

    def build_game_with_two_hat_society(
        self,
        task_prompt: str,
        solver_lobe: str = "game_craft_deepseek",
        critic_lobe: str = "deepseek_critic",
        best_of_n: int = 2,
        allow_teacher_escalation: bool = False,
    ) -> dict[str, Any]:
        """
        Full Two-Hat Autonomous Build Loop (0 extra GPU RAM!):
          1. Wake `solver_lobe` (`10 ms`) -> generate Best-of-N candidates -> grade each with
             real `node --check` + 6-frame headless Canvas runtime smoke test!
          2. Pick best candidate `v1`.
          3. Swap to `deepseek_critic.lobe` (`10 ms`, FRESH context — breaks Self-Correction Illusion!)
             with `v1` + exact runtime logs -> verdict: SHIP | REVISE_LOCAL | ESCALATE_TEACHER.
          4. If REVISE_LOCAL (or < 90): swap back to `solver_lobe` (`10 ms`), apply surgical patch -> `v2`.
          5. HARD MONOTONICITY ROLLBACK GUARD: accept `v2` ONLY if `score(v2) >= score(v1)` and no new crash!
          6. If still failing and `allow_teacher_escalation=True`: escalate to DeepSeek-V4.1-Flash!
        """
        trace: list[dict[str, Any]] = []
        has_solver = (LOBES_DIR / solver_lobe / "adapters" / "adapters.safetensors").exists()
        solver_weights = {solver_lobe: 1.0} if has_solver else {}

        with self.gpu_lease.acquire("iq_two_hat_society", self.brain.model_id):
            # Step 1: Best-of-N local candidates via solver_lobe
            best_v1 = None
            for i in range(max(1, best_of_n)):
                temp = 0.2 if i == 0 else 0.45
                out = self.brain.generate_text(
                    messages=[
                        {"role": "system", "content": AGENT_GAME_SYSTEM_PROMPT},
                        {"role": "user", "content": task_prompt},
                    ],
                    lobe_weights=solver_weights,
                    max_tokens=4200,
                    temp=temp,
                    enable_thinking=False,
                    strip_thinking=False,
                )
                ev = evaluate_game_html(out["text"])
                trace.append(
                    {
                        "stage": f"solver_draft_{i+1}",
                        "lobe": solver_lobe if has_solver else "base",
                        "swap_ms": out["swap_info"]["swap_ms"],
                        "score": ev["score"],
                        "js_ok": ev["js_syntax_valid"],
                        "runtime_ok": ev["runtime_ok"],
                        "draw_calls": ev["draw_calls"],
                        "tool_ok": ev["tool_valid"],
                    }
                )
                if best_v1 is None or ev["score"] > best_v1["eval"]["score"]:
                    best_v1 = {"raw": out["text"], "eval": ev}
                if ev["score"] >= 96 and ev["runtime_ok"]:
                    break

            assert best_v1 is not None
            current = best_v1

            # Step 2: `10 ms` swap to `deepseek_critic.lobe` in FRESH context!
            critique = self.critic.critique_draft(
                task_prompt, current["raw"], current["eval"], lobe_id=critic_lobe
            )
            trace.append(
                {
                    "stage": "critic_review",
                    "lobe": critic_lobe if critique["used_critic_lobe"] else "base_critic",
                    "swap_ms": critique["swap_ms"],
                    "verdict": critique["verdict"],
                    "issues": critique["issues"][:350],
                }
            )

            # Step 3: Surgical Local Revision + Hard Monotonicity Rollback Guard
            if critique["verdict"] == "REVISE_LOCAL" or (current["eval"]["score"] < 90 and critique["verdict"] != "SHIP"):
                failed_list = [f"- {k}: {v['desc']}" for k, v in current["eval"]["checks"].items() if not v["passed"]]
                draft_snippet = (current["eval"]["html"] or current["raw"])[:9500]
                rev_prompt = (
                    f"Original request:\n{task_prompt}\n\n"
                    f"Previous draft (score={current['eval']['score']}/100, runtime_ok={current['eval']['runtime_ok']}, "
                    f"error={current['eval']['js_error'] or current['eval']['runtime_error'] or 'none'}):\n"
                    f"```html\n{draft_snippet}\n```\n\n"
                    f"Fix ONLY these exact issues identified by the sandbox + critic:\n"
                    f"{critique['issues'] or chr(10).join(failed_list)}\n\n"
                    f"Output the complete, fixed <think> + <tool_call name=\"write_file\" path=\"game.html\">...</tool_call>."
                )
                rev_out = self.brain.generate_text(
                    messages=[
                        {"role": "system", "content": AGENT_GAME_SYSTEM_PROMPT},
                        {"role": "user", "content": rev_prompt},
                    ],
                    lobe_weights=solver_weights,
                    max_tokens=4200,
                    temp=0.2,
                    enable_thinking=False,
                    strip_thinking=False,
                )
                rev_ev = evaluate_game_html(rev_out["text"])
                # HARD MONOTONICITY GUARD: never regress!
                accepted = (
                    rev_ev["score"] >= current["eval"]["score"]
                    and (rev_ev["runtime_ok"] or not current["eval"]["runtime_ok"])
                )
                trace.append(
                    {
                        "stage": "solver_revision",
                        "lobe": solver_lobe if has_solver else "base",
                        "swap_ms": rev_out["swap_info"]["swap_ms"],
                        "score_before": current["eval"]["score"],
                        "score_after": rev_ev["score"],
                        "accepted": accepted,
                        "rolled_back": not accepted,
                    }
                )
                if accepted:
                    current = {"raw": rev_out["text"], "eval": rev_ev}

            # Step 4: Optional Smart API Escalation (ONLY when local society still couldn't reach quality bar!)
            escalated = False
            if allow_teacher_escalation and (
                critique["verdict"] == "ESCALATE_TEACHER" or current["eval"]["score"] < 80
            ):
                t_out = call_teacher_api(
                    messages=[
                        {"role": "system", "content": AGENT_GAME_SYSTEM_PROMPT},
                        {"role": "user", "content": task_prompt},
                    ],
                    max_tokens=12000,
                )
                t_ev = evaluate_game_html(t_out["text"])
                escalated = True
                trace.append(
                    {
                        "stage": "teacher_escalation",
                        "model": t_out["model"],
                        "score": t_ev["score"],
                        "runtime_ok": t_ev["runtime_ok"],
                    }
                )
                if t_ev["score"] > current["eval"]["score"]:
                    current = {"raw": t_out["text"], "eval": t_ev}

        return {
            "final_score": current["eval"]["score"],
            "runtime_ok": current["eval"]["runtime_ok"],
            "draw_calls": current["eval"]["draw_calls"],
            "tool_valid": current["eval"]["tool_valid"],
            "escalated_to_teacher": escalated,
            "critic_verdict": critique["verdict"],
            "trace": trace,
            "html": current["eval"]["html"],
        }

    def solve_neuro_symbolic(
        self,
        problem: str,
        max_rounds: int = 2,
    ) -> dict[str, Any]:
        """
        Wave 4 IQ Multiplier #1 — Neuro-Symbolic Python/Math Solver (rStar2-Agent / ReTool pattern):
        Prompts the local model to write a crisp Python script to solve/verify math, logic, or
        constraint problems deterministically, executes it locally, and feeds stderr/stdout back!
        """
        sys_p = (
            "You are a Neuro-Symbolic problem solver. Never guess arithmetic, combinatorics, or logic in your head.\n"
            "Write a short, self-contained Python script inside ```python ... ``` that computes and prints the exact verified answer."
        )
        history = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": problem},
        ]
        steps = []
        final_stdout = ""
        with self.gpu_lease.acquire("neuro_symbolic_solver", self.brain.model_id):
            for r in range(1, max_rounds + 1):
                out = self.brain.generate_text(history, lobe_weights={}, max_tokens=500, temp=0.15)
                code_m = re.search(r"```python\s*(.*?)```", out["text"], re.DOTALL | re.IGNORECASE)
                if not code_m:
                    steps.append({"round": r, "output": out["text"], "executed": False})
                    return {"ok": True, "answer": out["text"], "steps": steps}
                code = code_m.group(1).strip()
                exec_res = run_python_symbolic_sandbox(code)
                steps.append({"round": r, "code": code, "exec": exec_res})
                if exec_res["ok"] and exec_res["stdout"]:
                    final_stdout = exec_res["stdout"]
                    # Final concise human explanation grounded in exact executed stdout
                    history.append({"role": "assistant", "content": out["text"]})
                    history.append(
                        {
                            "role": "user",
                            "content": f"Python execution succeeded with exact stdout:\n{final_stdout}\n\nState the final answer concisely.",
                        }
                    )
                    fin = self.brain.generate_text(history, lobe_weights={}, max_tokens=180, temp=0.1)
                    return {"ok": True, "verified_stdout": final_stdout, "answer": fin["text"], "steps": steps}
                # Self-correct on stderr!
                history.append({"role": "assistant", "content": out["text"]})
                history.append(
                    {
                        "role": "user",
                        "content": f"Your Python script failed with stderr:\n{exec_res['stderr']}\nFix the bug and output corrected ```python ... ``` code.",
                    }
                )
        return {"ok": False, "verified_stdout": final_stdout, "answer": "Failed after max rounds.", "steps": steps}
