from __future__ import annotations

import fcntl
import gc
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from .config import DATA_DIR, ensure_dirs

GPU_LEASE_FILE = DATA_DIR / "gpu_lease.lock"
GPU_STATE_FILE = DATA_DIR / "gpu_lease_state.json"


class OneModelGPULease:
    """
    Durable, crash-safe OS file-lock enforcing the STRICT 'Only One Model at a Time' rule
    on Apple Silicon unified memory:
      - Only one process/role (serving vs. training) may hold the Metal GPU at any instant.
      - Supports optional unload/reload hooks for an external serving harness (e.g. DeepSeek/Qwen4).
      - Automatically flushes MLX Metal cache & Python GC on release so peak RAM drops back to ~0.
    """

    def __init__(
        self,
        lock_path: Path = GPU_LEASE_FILE,
        state_path: Path = GPU_STATE_FILE,
    ):
        ensure_dirs()
        self.lock_path = Path(lock_path)
        self.state_path = Path(state_path)

    def current_holder(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"holder": None, "pid": None, "acquired_at": None}
        try:
            return json.loads(self.state_path.read_text())
        except Exception:
            return {"holder": None, "pid": None, "acquired_at": None}

    @staticmethod
    def flush_metal_gpu() -> None:
        """Aggressively reclaim Metal unified memory after unloading a model."""
        gc.collect()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    @contextmanager
    def acquire(
        self,
        role: str,
        model_id: str,
        timeout_s: float = 120.0,
        on_before_acquire: Optional[Callable[[], None]] = None,
        on_after_release: Optional[Callable[[], None]] = None,
    ) -> Iterator[dict[str, Any]]:
        """
        Acquire exclusive Apple Silicon GPU ownership.
        Blocks until any active model finishes & releases the lease (or raises TimeoutError).
        """
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        deadline = time.time() + timeout_s
        acquired = False
        try:
            if on_before_acquire is not None:
                on_before_acquire()

            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
                except BlockingIOError:
                    if time.time() >= deadline:
                        raise TimeoutError(
                            f"Timed out waiting {timeout_s}s for GPU lease (held by {self.current_holder()})"
                        )
                    time.sleep(0.25)

            meta = {
                "holder": role,
                "model_id": model_id,
                "pid": os.getpid(),
                "acquired_at": time.time(),
            }
            self.state_path.write_text(json.dumps(meta, indent=2))
            yield meta
        finally:
            self.flush_metal_gpu()
            if acquired:
                try:
                    self.state_path.write_text(
                        json.dumps({"holder": None, "pid": None, "released_at": time.time()}, indent=2)
                    )
                except Exception:
                    pass
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except Exception:
                    pass
            os.close(fd)
            if on_after_release is not None:
                on_after_release()
