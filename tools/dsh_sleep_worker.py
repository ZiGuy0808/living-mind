from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from living_mind.config import StudyConfig
from living_mind.daemon import EpisodicForgeQueue
from living_mind.gpu_lease import OneModelGPULease

MODELCTL = Path(os.environ.get("MODELCTL_PATH", str(Path.home() / "modelctl")))


def _modelctl(cmd: str) -> tuple[bool, str]:
    if not MODELCTL.exists():
        return True, "modelctl not present"
    try:
        p = subprocess.run([str(MODELCTL), cmd], capture_output=True, text=True, timeout=120)
        return p.returncode == 0, (p.stdout + "\n" + p.stderr).strip()
    except Exception as e:
        return False, str(e)


def _was_splash_running() -> bool:
    try:
        p = subprocess.run(["pgrep", "-f", "splash.*--port 8000"], capture_output=True, text=True)
        return p.returncode == 0
    except Exception:
        return False


def main() -> None:
    queue = EpisodicForgeQueue()
    job = queue.next_pending_job()
    if not job:
        print("[dsh_sleep_worker] No pending sleep jobs.", flush=True)
        return

    lease = OneModelGPULease()
    restart_splash = _was_splash_running()
    print(f"[dsh_sleep_worker] Processing job #{job['id']} ({job['kind']} -> {job['target_id']}) | splash_was_up={restart_splash}", flush=True)

    # Strict One-Model-at-a-Time coordination: cleanly stop Splash/Strata before loading Qwen4 MLX!
    if restart_splash:
        ok_stop, msg = _modelctl("stop")
        print(f"[dsh_sleep_worker] modelctl stop -> ok={ok_stop} ({msg[:160]})", flush=True)
        time.sleep(2.0)

    try:
        from living_mind.brain import LivingBrain
        from living_mind.study_engine import StudyEngine
        from living_mind.vault import ExactVault

        vault = ExactVault()
        model_id = os.environ.get("LIVING_MIND_MODEL", "mlx-community/Qwen3.5-4B-MLX-4bit")
        brain = LivingBrain(model_id)
        eng = StudyEngine(vault, brain)

        while job:
            queue.mark_job(job["id"], "running")
            try:
                if job["kind"] == "book_study":
                    res = eng.run_study_sync(
                        job["target_id"],
                        StudyConfig(
                            rank=16,
                            scale=2.0,
                            num_layers=16,
                            learning_rate=1.3e-4,
                            initial_iters=48,
                            max_rl_rounds=2,
                            rl_iters_per_round=24,
                            exam_questions=4,
                            mastery_target=0.99,
                            use_context_distillation=True,
                        ),
                    )
                    queue.mark_job(job["id"], "done", res.to_dict())
                    print(f"[dsh_sleep_worker] SEALED {job['target_id']} ({res.adapter_size_mb} MB)", flush=True)
                else:
                    queue.mark_job(job["id"], "done", {"note": f"Unsupported kind {job['kind']}"})
            except Exception as e:
                queue.mark_job(job["id"], "failed", {"error": str(e)})
                print(f"[dsh_sleep_worker] FAILED job #{job['id']}: {e}", flush=True)

            job = queue.next_pending_job()
    finally:
        # Cleanly release MLX Metal memory before restoring Splash if it was running!
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass
        if restart_splash:
            ok_start, msg = _modelctl("splash")
            print(f"[dsh_sleep_worker] modelctl splash restored -> ok={ok_start} ({msg[:160]})", flush=True)


if __name__ == "__main__":
    main()
