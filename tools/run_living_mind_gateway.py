from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import uvicorn


def _stop_modelctl_if_present() -> None:
    mctl = Path(os.environ.get("MODELCTL_PATH", str(Path.home() / "modelctl")))
    if mctl.exists():
        print("[living-mind-gateway] Enforcing One-Model-at-a-Time: running modelctl stop...", flush=True)
        subprocess.run([str(mctl), "stop"], check=False)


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
    args = parser.parse_args()

    os.environ["LIVING_MIND_MODEL"] = args.model
    os.environ["LIVING_MIND_DATA"] = args.data_dir

    if not args.no_stop_modelctl:
        _stop_modelctl_if_present()

    from living_mind.openai_gateway import create_openai_app

    app = create_openai_app(model_id=args.model)
    print(f"[living-mind-gateway] Starting localhost-only OpenAI MLX Gateway on http://127.0.0.1:{args.port}/v1", flush=True)
    print(f"[living-mind-gateway] Model={args.model} | Data={args.data_dir}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
