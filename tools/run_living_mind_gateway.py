from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

import uvicorn


def _stop_modelctl_if_present() -> None:
    mctl = Path(os.environ.get("MODELCTL_PATH", str(Path.home() / "modelctl")))
    if mctl.exists():
        print("[living-mind-gateway] Enforcing One-Model-at-a-Time: running modelctl stop...", flush=True)
        subprocess.run([str(mctl), "stop"], check=False)


def _create_app(model_id: str, warmup: bool):
    from living_mind.openai_gateway import create_openai_app

    if not warmup:
        return create_openai_app(model_id=model_id)

    import living_mind.openai_gateway as gateway_module

    created = []
    original_brain_cls = gateway_module.LivingBrain

    class _WarmupTrackingBrain(original_brain_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    gateway_module.LivingBrain = _WarmupTrackingBrain
    try:
        app = create_openai_app(model_id=model_id)
    finally:
        gateway_module.LivingBrain = original_brain_cls

    if created:
        brain = created[0]
        print(
            f"[living-mind-gateway] --warmup: pre-loading MLX model '{model_id}' before serving ...",
            flush=True,
        )
        t0 = time.perf_counter()
        brain.ensure_loaded()
        elapsed = time.perf_counter() - t0
        status = brain.status()
        print(
            f"[living-mind-gateway] --warmup: model pre-loaded in {elapsed:.2f}s "
            f"(active={status.get('active_mem_mb', '?')} MB, peak={status.get('peak_mem_mb', '?')} MB)",
            flush=True,
        )
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Living Mind V3 OpenAI-Compatible Live Cartridge MLX Gateway")
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("LIVING_MIND_MODEL", str(Path.home() / "splash-models" / "unbound-mlx-4bit")),
    )
    parser.add_argument("--data-dir", type=str, default=os.environ.get("LIVING_MIND_DATA", "./data_qwen4"))
    parser.add_argument("--no-stop-modelctl", action="store_true")
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Pre-load the MLX base model on startup so turn 1 has zero cold-load wait (off by default).",
    )
    args = parser.parse_args()

    os.environ["LIVING_MIND_MODEL"] = args.model
    os.environ["LIVING_MIND_DATA"] = args.data_dir

    if not args.no_stop_modelctl:
        _stop_modelctl_if_present()

    app = _create_app(args.model, args.warmup)
    print(f"[living-mind-gateway] Starting localhost-only OpenAI MLX Gateway on http://127.0.0.1:{args.port}/v1", flush=True)
    print(f"[living-mind-gateway] Model={args.model} | Data={args.data_dir}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
