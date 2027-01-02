from __future__ import annotations

import fcntl
import gc
import json
import os
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from .config import DATA_DIR, ensure_dirs

GPU_LEASE_FILE = DATA_DIR / "gpu_lease.lock"
GPU_STATE_FILE = DATA_DIR / "gpu_lease_state.json"


def get_disk_free_gb(path: str = "/") -> float:
    """Return available disk space in GiB for the given filesystem path."""
    try:
        usage = shutil.disk_usage(path)
        return usage.free / (1024.0 ** 3)
    except Exception:
        return 999.0


def get_swap_used_mb() -> float:
    """Return macOS swap used in MiB via sysctl vm.swapusage (0.0 if unavailable)."""
    try:
        proc = subprocess.run(
            ["sysctl", "vm.swapusage"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        m = re.search(r"used\s*=\s*([0-9.]+)M", proc.stdout or "")
        return float(m.group(1)) if m else 0.0
    except Exception:
        return 0.0


def get_system_gpu_allocated_gb() -> Optional[float]:
    """Return system-wide Apple Silicon GPU allocated memory in GiB via ioreg (None if unavailable)."""
    try:
        proc = subprocess.run(
            ["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        m = re.search(r'"Alloc system memory"\s*=\s*(\d+)', proc.stdout or "")
        if m:
            return int(m.group(1)) / (1024.0 ** 3)
    except Exception:
        pass
    return None


def configure_safe_mlx_memory(cache_limit_gb: float = 2.0) -> None:
    """Cap MLX Metal buffer cache so training/inference never hoards dead unified memory."""
    try:
        import mlx.core as mx
        limit_bytes = int(max(0.25, cache_limit_gb) * (1024 ** 3))
        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(limit_bytes)
        elif hasattr(mx, "metal") and hasattr(mx.metal, "set_cache_limit"):
            mx.metal.set_cache_limit(limit_bytes)
    except Exception:
        pass


def _own_mlx_active_gb() -> float:
    """Return MLX active + cache memory owned by THIS process in GiB."""
    try:
        import mlx.core as mx
        active = mx.get_active_memory() if hasattr(mx, "get_active_memory") else 0
        cache = mx.get_cache_memory() if hasattr(mx, "get_cache_memory") else 0
        return (active + cache) / (1024.0 ** 3)
    except Exception:
        return 0.0


def wait_for_gpu_memory_clear(max_allocated_gb: float = 6.0, timeout_s: float = 30.0) -> float:
    """
    Wait until EXTERNAL system GPU allocated memory (excluding this process's own MLX model)
    drops below max_allocated_gb so a newly launched model never overlaps with another process
    still holding or releasing 30 GB wired Metal pages.
    """
    deadline = time.time() + max(1.0, timeout_s)
    last_gb = get_system_gpu_allocated_gb()
    while last_gb is not None:
        own_gb = _own_mlx_active_gb()
        external_gb = max(0.0, last_gb - own_gb)
        if external_gb <= max_allocated_gb:
            return float(external_gb)
        if time.time() >= deadline:
            raise RuntimeError(
                f"[LM-MEM-GUARD] Refusing GPU load: external Metal GPU still has {external_gb:.2f} GB "
                f"(total={last_gb:.2f} GB, own={own_gb:.2f} GB, limit={max_allocated_gb:.1f} GB) after {timeout_s:.0f}s."
            )
        print(
            f"[LM-MEM-GUARD] Waiting for external Metal GPU to clear: external={external_gb:.2f} GB "
            f"(total={last_gb:.2f} GB, own={own_gb:.2f} GB) > {max_allocated_gb:.1f} GB",
            flush=True,
        )
        time.sleep(1.0)
        last_gb = get_system_gpu_allocated_gb()
    return 0.0


def check_runtime_memory_guard(
    *,
    swap_baseline_mb: float,
    max_swap_delta_mb: float = 2500.0,
    min_disk_free_gb: float = 2.0,
    max_active_gb: float = 44.0,
    label: str = "gpu_step",
) -> dict[str, float]:
    """Fail-closed runtime memory circuit breaker for training/eval loops."""
    disk_gb = get_disk_free_gb("/")
    swap_mb = get_swap_used_mb()
    swap_delta = max(0.0, swap_mb - swap_baseline_mb)
    active_gb = 0.0
    try:
        import mlx.core as mx
        if hasattr(mx, "get_active_memory"):
            active_gb = mx.get_active_memory() / (1024.0 ** 3)
        elif hasattr(mx, "metal") and hasattr(mx.metal, "get_active_memory"):
            active_gb = mx.metal.get_active_memory() / (1024.0 ** 3)
    except Exception:
        pass

    if disk_gb < min_disk_free_gb:
        OneModelGPULease.flush_metal_gpu()
        raise RuntimeError(
            f"[LM-MEM-GUARD] Aborting {label}: disk free {disk_gb:.2f} GiB < {min_disk_free_gb:.1f} GiB"
        )
    if swap_delta > max_swap_delta_mb:
        OneModelGPULease.flush_metal_gpu()
        raise RuntimeError(
            f"[LM-MEM-GUARD] Aborting {label}: swap jumped +{swap_delta:.0f} MiB "
            f"(baseline={swap_baseline_mb:.0f} -> now={swap_mb:.0f} MiB, limit=+{max_swap_delta_mb:.0f} MiB)"
        )
    if active_gb > max_active_gb:
        OneModelGPULease.flush_metal_gpu()
        raise RuntimeError(
            f"[LM-MEM-GUARD] Aborting {label}: MLX active memory {active_gb:.2f} GiB > {max_active_gb:.1f} GiB"
        )
    return {"disk_free_gb": disk_gb, "swap_used_mb": swap_mb, "swap_delta_mb": swap_delta, "active_gb": active_gb}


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

            if os.environ.get("LIVING_MIND_SKIP_MEM_GUARD", "0") != "1":
                disk_gb = get_disk_free_gb("/")
                if disk_gb < 2.5:
                    raise RuntimeError(
                        f"[LM-MEM-GUARD] Refusing GPU acquire for {role}: disk free {disk_gb:.2f} GiB < 2.5 GiB"
                    )
                wait_for_gpu_memory_clear(max_allocated_gb=6.0, timeout_s=30.0)
                configure_safe_mlx_memory(cache_limit_gb=2.0)

            meta = {
                "holder": role,
                "model_id": model_id,
                "pid": os.getpid(),
                "acquired_at": time.time(),
                "swap_baseline_mb": get_swap_used_mb(),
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
