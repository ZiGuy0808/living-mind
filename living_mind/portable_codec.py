from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from safetensors.numpy import load_file as _load_safetensors_numpy
from safetensors.numpy import save_file as _save_safetensors_numpy

# ─── Portable Living Mind / CUDA-PEFT INT8 Codec (zero-MLX dependency) ────────
# Bit-exact NumPy implementation of living_mind.cartridge_codec's per-row INT8
# format (`adapters.int8.safetensors`, keys `k.__q` int8 + `k.__s` fp16), plus
# MLX <-> HuggingFace PEFT LoRA key/shape mapping. Optional PyTorch helpers are
# imported lazily and never required for the NumPy path.

INT8_Q_SUFFIX = ".__q"
INT8_S_SUFFIX = ".__s"
DEFAULT_PEFT_PREFIX = "base_model.model."


def _import_torch():
    try:
        import torch  # type: ignore

        return torch
    except Exception as exc:  # pragma: no cover - torch is optional
        raise ImportError(
            "PyTorch helpers require torch to be installed; use the NumPy API instead."
        ) from exc


def torch_available() -> bool:
    try:
        import torch  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def _is_torch_tensor(value: Any) -> bool:
    cls = type(value)
    return cls.__module__.split(".")[0] == "torch" and hasattr(value, "detach")


def _to_numpy(value: Any, dtype: Any = np.float32) -> np.ndarray:
    """Convert a NumPy array, Python sequence, or lazy PyTorch tensor to NumPy."""
    if _is_torch_tensor(value):
        value = value.detach().to(device="cpu").numpy()
    arr = np.asarray(value)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return np.ascontiguousarray(arr)


def _resolve_numpy_dtype(dtype: Any) -> Optional[np.dtype]:
    if dtype is None:
        return np.dtype(np.float32)
    if isinstance(dtype, np.dtype):
        return dtype
    if dtype in (np.float32, np.float16, np.float64, np.int8, np.int32, np.uint8):
        return np.dtype(dtype)
    if isinstance(dtype, str):
        key = dtype.strip().lower().replace("torch.", "").replace("np.", "")
        mapping = {
            "float32": np.float32,
            "fp32": np.float32,
            "f32": np.float32,
            "float": np.float32,
            "float16": np.float16,
            "fp16": np.float16,
            "f16": np.float16,
            "half": np.float16,
            "int8": np.int8,
            "i8": np.int8,
        }
        if key in mapping:
            return np.dtype(mapping[key])
        if key in ("bfloat16", "bf16"):
            raise ValueError(
                "NumPy has no native bfloat16 dtype; request float32/float16 or use the "
                "optional PyTorch helpers (unpack_mlx_cartridge_torch / load_cartridge_tensors_torch)."
            )
        try:
            return np.dtype(key)
        except Exception as exc:
            raise ValueError(f"Unsupported NumPy dtype: {dtype!r}") from exc
    # torch dtype passed without torch backend request
    if type(dtype).__module__.split(".")[0] == "torch":
        name = str(dtype).replace("torch.", "")
        return _resolve_numpy_dtype(name)
    try:
        return np.dtype(dtype)
    except Exception as exc:
        raise ValueError(f"Unsupported NumPy dtype: {dtype!r}") from exc


def adapter_weight_path(adapter_dir: Path) -> Optional[Path]:
    """Return the active weight file, preferring INT8 packed over FP16/BF16 safetensors."""
    adapter_dir = Path(adapter_dir)
    p_int8 = adapter_dir / "adapters.int8.safetensors"
    if p_int8.exists():
        return p_int8
    p_fp = adapter_dir / "adapters.safetensors"
    if p_fp.exists():
        return p_fp
    return None


def has_sealed_adapter(lobe_dir: Path) -> bool:
    return adapter_weight_path(Path(lobe_dir) / "adapters") is not None


def adapter_size_mb(lobe_dir: Path) -> float:
    p = adapter_weight_path(Path(lobe_dir) / "adapters")
    if p is None:
        return 0.0
    return round(p.stat().st_size / (1024 * 1024), 2)


# ─── Per-row INT8 Pack / Unpack (NumPy) ──────────────────────────────────────


def pack_int8_tensors(tensors: dict[str, Any]) -> dict[str, np.ndarray]:
    """
    Pack float LoRA tensors into Living Mind's per-row INT8 representation.

    Exact parity with `cartridge_codec.save_cartridge_int8`:
      - cast to float32;
      - if ndim >= 2 and size >= 64: per-row last-axis symmetric int8 with fp16 scale:
            max_abs = max(|x|, axis=-1, keepdims=True)
            scale   = where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(float16)
            q       = clip(rint(x / scale.astype(float32)), -127, 127).astype(int8)
        stored as f"{k}.__q" (int8) and f"{k}.__s" (float16);
      - otherwise store f"{k}" directly as float16.
    """
    packed: dict[str, np.ndarray] = {}
    for k, value in tensors.items():
        arr = _to_numpy(value, np.float32)
        if arr.ndim >= 2 and arr.size >= 64:
            max_abs = np.max(np.abs(arr), axis=-1, keepdims=True)
            scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float16)
            q = np.clip(np.rint(arr / scale.astype(np.float32)), -127, 127).astype(np.int8)
            packed[f"{k}{INT8_Q_SUFFIX}"] = np.ascontiguousarray(q)
            packed[f"{k}{INT8_S_SUFFIX}"] = np.ascontiguousarray(scale)
        else:
            packed[k] = np.ascontiguousarray(arr.astype(np.float16))
    return packed


def _q_base_name(key: str) -> Optional[str]:
    if key.endswith(INT8_Q_SUFFIX):
        return key[: -len(INT8_Q_SUFFIX)]
    if key.endswith(".q") and not key.endswith(".__q"):
        return key[:-2]
    return None


def _find_scale_key(raw: dict[str, Any], base: str, q_key: str) -> Optional[str]:
    candidates = [f"{base}{INT8_S_SUFFIX}", f"{base}.s"]
    if q_key.endswith(".q"):
        candidates.append(f"{base}.s")
    if q_key.endswith(".__q"):
        candidates = [f"{base}{INT8_S_SUFFIX}", f"{base}.s"]
    for cand in candidates:
        if cand in raw:
            return cand
    return None


def unpack_int8_tensors(
    raw: dict[str, Any],
    dtype: Any = np.float32,
) -> dict[str, np.ndarray]:
    """
    Unpack INT8 keys from a raw safetensors dict to dequantized NumPy tensors.

    Matches `cartridge_codec.load_cartridge_tensors` casting order: cast `q` and scale `s`
    to the target dtype first, then multiply in that dtype. Missing scale keys raise
    KeyError; mismatched scale shapes raise ValueError.
    """
    target = _resolve_numpy_dtype(dtype)
    out: dict[str, np.ndarray] = {}
    q_bases: set[str] = set()
    for k in raw.keys():
        base = _q_base_name(k)
        if base is not None:
            q_bases.add(base)

    for k, v in raw.items():
        base = _q_base_name(k)
        if base is not None:
            s_key = _find_scale_key(raw, base, k)
            if s_key is None:
                raise KeyError(f"INT8 tensor {k} has no matching scale key for base {base!r}")
            q_arr = _to_numpy(v, target)
            s_arr = _to_numpy(raw[s_key], target)
            expected_shape = tuple(q_arr.shape[:-1]) + (1,)
            if tuple(s_arr.shape) != expected_shape:
                raise ValueError(
                    f"Scale shape mismatch for {base}: got {tuple(s_arr.shape)}, "
                    f"expected {expected_shape}"
                )
            out[base] = np.ascontiguousarray(q_arr * s_arr)
        elif k.endswith(INT8_S_SUFFIX) or (k.endswith(".s") and k[:-2] in q_bases):
            continue
        else:
            out[k] = np.ascontiguousarray(_to_numpy(v, target))
    return out


def _resolve_weight_file(path: Path) -> Path:
    path = Path(path)
    if path.is_file():
        return path
    if path.is_dir():
        # Accept either the `adapters/` directory or the lobe directory containing it.
        found = adapter_weight_path(path)
        if found is not None:
            return found
        if (path / "adapters").is_dir():
            found = adapter_weight_path(path / "adapters")
            if found is not None:
                return found
    raise FileNotFoundError(f"No adapter weights found in {path}")


def unpack_mlx_cartridge_numpy(
    path: Path,
    dtype: Any = np.float32,
) -> dict[str, np.ndarray]:
    """Load and dequantize an MLX `.safetensors` cartridge file or adapter directory into NumPy."""
    weight_path = _resolve_weight_file(Path(path))
    raw = _load_safetensors_numpy(str(weight_path))
    return unpack_int8_tensors(raw, dtype=dtype)


def load_cartridge_tensors(
    adapter_dir: Path,
    dtype: Any = np.float32,
    *,
    backend: str = "auto",
    device: str = "cpu",
) -> dict[str, Any]:
    """Load either INT8-packed or FP16/BF16/FP32 LoRA tensors (NumPy by default, torch optional)."""
    if backend == "torch" or (
        backend == "auto"
        and dtype is not None
        and type(dtype).__module__.split(".")[0] == "torch"
    ):
        return load_cartridge_tensors_torch(Path(adapter_dir), dtype=dtype, device=device)
    path = Path(adapter_dir)
    if path.is_file():
        weight_path = path
    else:
        found = adapter_weight_path(path)
        if found is None and (path / "adapters").is_dir():
            found = adapter_weight_path(path / "adapters")
        if found is None:
            raise FileNotFoundError(f"No adapter weights found in {adapter_dir}")
        weight_path = found
    raw = _load_safetensors_numpy(str(weight_path))
    return unpack_int8_tensors(raw, dtype=dtype)


def unpack_mlx_cartridge(
    path: Path,
    dtype: Any = np.float32,
    *,
    backend: str = "auto",
    device: str = "cpu",
) -> dict[str, Any]:
    """Dispatch unpack to NumPy (default) or PyTorch when requested via backend/dtype."""
    if backend == "torch" or (
        backend == "auto"
        and dtype is not None
        and type(dtype).__module__.split(".")[0] == "torch"
    ):
        return unpack_mlx_cartridge_torch(Path(path), dtype=dtype, device=device)
    return unpack_mlx_cartridge_numpy(Path(path), dtype=dtype)


def save_cartridge_int8(
    tensors: dict[str, Any],
    adapter_dir: Path,
    keep_fp16: bool = False,
    fp16_name: str = "adapters.safetensors",
) -> dict[str, Any]:
    """Write Living Mind `.int8.safetensors` format using NumPy + safetensors."""
    adapter_dir = Path(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    packed = pack_int8_tensors(tensors)
    out_path = adapter_dir / "adapters.int8.safetensors"
    _save_safetensors_numpy(packed, str(out_path))
    if not keep_fp16:
        old_fp = adapter_dir / fp16_name
        if old_fp.exists():
            old_fp.unlink()
    return {
        "path": str(out_path),
        "format": "int8_per_channel",
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "pack_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def pack_cartridge_weights(tensors: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Pack float LoRA tensors and write them to an explicit `.safetensors` path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    packed = pack_int8_tensors(tensors)
    _save_safetensors_numpy(packed, str(out_path))
    return {
        "path": str(out_path),
        "format": "int8_per_channel",
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "pack_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


# ─── Optional Lazy PyTorch Helpers ───────────────────────────────────────────


def adapter_weight_path_torch(adapter_dir: Path) -> Optional[Path]:
    return adapter_weight_path(adapter_dir)


def unpack_mlx_cartridge_torch(
    path: Path,
    dtype: Any = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """PyTorch INT8 unpack matching docs/CUDA_PEFT_SPEC.md Section 2.3."""
    torch = _import_torch()
    from safetensors.torch import load_file as load_torch_file

    target_dtype = dtype if dtype is not None else torch.bfloat16
    weight_path = _resolve_weight_file(Path(path))
    raw = load_torch_file(str(weight_path), device="cpu")
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k.endswith(INT8_Q_SUFFIX):
            base = k[: -len(INT8_Q_SUFFIX)]
            s_key = f"{base}{INT8_S_SUFFIX}"
            if s_key not in raw and f"{base}.s" in raw:
                s_key = f"{base}.s"
            if s_key not in raw:
                raise KeyError(f"INT8 tensor {k} has no matching scale key for base {base!r}")
            q = v.to(target_dtype)
            s = raw[s_key].to(target_dtype)
            expected_scale_shape = tuple(q.shape[:-1]) + (1,)
            if tuple(s.shape) != expected_scale_shape:
                raise ValueError(
                    f"Scale shape mismatch for {base}: got {tuple(s.shape)}, "
                    f"expected {expected_scale_shape}"
                )
            out[base] = (q * s).to(device)
        elif k.endswith(INT8_S_SUFFIX):
            continue
        else:
            out[k] = v.to(target_dtype).to(device)
    return out


def load_cartridge_tensors_torch(
    adapter_dir: Path,
    dtype: Any = None,
    device: str = "cpu",
) -> dict[str, Any]:
    torch = _import_torch()
    target_dtype = dtype if dtype is not None else torch.bfloat16
    path = adapter_weight_path_torch(Path(adapter_dir))
    if path is None and (Path(adapter_dir) / "adapters").is_dir():
        path = adapter_weight_path_torch(Path(adapter_dir) / "adapters")
    if path is None:
        raise FileNotFoundError(f"No adapter weights found in {adapter_dir}")
    return unpack_mlx_cartridge_torch(path, dtype=target_dtype, device=device)


def save_cartridge_int8_torch(
    tensors: dict[str, Any],
    adapter_dir: Path,
    keep_fp16: bool = False,
    fp16_name: str = "adapters.safetensors",
) -> dict[str, Any]:
    """PyTorch-native INT8 packer matching docs/CUDA_PEFT_SPEC.md Section 2.4."""
    torch = _import_torch()
    from safetensors.torch import save_file as save_torch_file

    adapter_dir = Path(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    packed: dict[str, Any] = {}
    t0 = time.perf_counter()
    for k, tensor in tensors.items():
        if _is_torch_tensor(tensor):
            arr = tensor.detach().to(device="cpu", dtype=torch.float32).numpy()
        else:
            arr = np.asarray(tensor, dtype=np.float32)
        if arr.ndim >= 2 and arr.size >= 64:
            max_abs = np.max(np.abs(arr), axis=-1, keepdims=True)
            scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float16)
            q = np.clip(np.rint(arr / scale.astype(np.float32)), -127, 127).astype(np.int8)
            packed[f"{k}{INT8_Q_SUFFIX}"] = torch.from_numpy(np.ascontiguousarray(q))
            packed[f"{k}{INT8_S_SUFFIX}"] = torch.from_numpy(np.ascontiguousarray(scale))
        else:
            packed[k] = torch.from_numpy(np.ascontiguousarray(arr.astype(np.float16)))
    out_path = adapter_dir / "adapters.int8.safetensors"
    save_torch_file(packed, str(out_path))
    if not keep_fp16:
        old_fp = adapter_dir / fp16_name
        if old_fp.exists():
            old_fp.unlink()
    return {
        "path": str(out_path),
        "format": "int8_per_channel",
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "pack_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


# ─── MLX <-> HuggingFace PEFT LoRA Key / Shape Mapping ───────────────────────


def _canonical_mlx_base(base: str) -> str:
    """Normalize legacy MLX dense prefixes to the standard `model.layers.*` path."""
    if base.startswith("language_model.model."):
        return base[len("language_model.") :]
    return base


def mlx_key_to_peft_key(mlx_key: str, peft_prefix: str = DEFAULT_PEFT_PREFIX) -> str:
    """Map `<base>.lora_a` / `.lora_b` to PEFT `...lora_A.weight` / `lora_B.weight`."""
    if mlx_key.endswith(".lora_a"):
        base = mlx_key[: -len(".lora_a")]
        suffix = ".lora_A.weight"
    elif mlx_key.endswith(".lora_b"):
        base = mlx_key[: -len(".lora_b")]
        suffix = ".lora_B.weight"
    else:
        raise ValueError(f"Unsupported adapter key: {mlx_key}")
    base = _canonical_mlx_base(base)
    return f"{peft_prefix}{base}{suffix}"


def peft_key_to_mlx_key(
    peft_key: str,
    peft_prefix: str = DEFAULT_PEFT_PREFIX,
    legacy_prefix: Optional[str] = None,
) -> str:
    """Map PEFT `...lora_A.weight` / `lora_B.weight` back to MLX `.lora_a` / `.lora_b`."""
    key = peft_key
    if key.startswith(peft_prefix):
        key = key[len(peft_prefix) :]
    elif key.startswith(DEFAULT_PEFT_PREFIX):
        key = key[len(DEFAULT_PEFT_PREFIX) :]
    if key.endswith(".lora_A.weight"):
        base = key[: -len(".lora_A.weight")]
        suffix = ".lora_a"
    elif key.endswith(".lora_B.weight"):
        base = key[: -len(".lora_B.weight")]
        suffix = ".lora_b"
    else:
        raise ValueError(f"Unsupported PEFT adapter key: {peft_key}")
    if legacy_prefix:
        base = legacy_prefix + base
    return f"{base}{suffix}"


def _cast_output(arr: np.ndarray, dtype: Any) -> np.ndarray:
    if dtype is not None:
        arr = arr.astype(_resolve_numpy_dtype(dtype), copy=False)
    return np.ascontiguousarray(arr)


def _paired_lora_bases(tensors: dict[str, Any], a_suffix: str, b_suffix: str) -> list[str]:
    bases: list[str] = []
    for key in tensors.keys():
        if key.endswith(a_suffix):
            base = key[: -len(a_suffix)]
            if base not in bases:
                bases.append(base)
        elif key.endswith(b_suffix):
            base = key[: -len(b_suffix)]
            if base not in bases:
                bases.append(base)
    for base in bases:
        a_key = f"{base}{a_suffix}"
        b_key = f"{base}{b_suffix}"
        if a_key not in tensors:
            raise KeyError(f"Missing {a_suffix} for {base}")
        if b_key not in tensors:
            raise KeyError(f"Missing {b_suffix} for {base}")
    for key in tensors.keys():
        if not (key.endswith(a_suffix) or key.endswith(b_suffix)):
            raise ValueError(f"Unsupported adapter key: {key}")
    return sorted(bases)


def mlx_lora_to_peft(
    mlx_tensors: dict[str, Any],
    *,
    scale: float = 1.0,
    fold_scale: bool = True,
    rank: Optional[int] = None,
    dtype: Any = None,
    peft_prefix: str = DEFAULT_PEFT_PREFIX,
) -> dict[str, np.ndarray]:
    """
    Convert an MLX LoRA state dict to HuggingFace PEFT state dict.

      - `lora_a` shape (d_in, r) -> PEFT `lora_A.weight` shape (r, d_in)  = A.T
      - `lora_b` shape (r, d_out) -> PEFT `lora_B.weight` shape (d_out, r) = B.T * scale (when fold_scale)
    """
    peft_state: dict[str, np.ndarray] = {}
    bases = _paired_lora_bases(mlx_tensors, ".lora_a", ".lora_b")
    for base in bases:
        a = _to_numpy(mlx_tensors[f"{base}.lora_a"], None)
        b = _to_numpy(mlx_tensors[f"{base}.lora_b"], None)
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(f"Expected 2D lora_a/lora_b for {base}: got {a.shape}, {b.shape}")
        if a.shape[1] != b.shape[0]:
            raise ValueError(
                f"Rank mismatch for {base}: lora_a={tuple(a.shape)}, lora_b={tuple(b.shape)}"
            )
        if rank is not None and (a.shape[1] != rank or b.shape[0] != rank):
            raise ValueError(
                f"Rank mismatch for {base}: lora_a={tuple(a.shape)}, lora_b={tuple(b.shape)}, "
                f"config rank={rank}"
            )
        arr_dtype = _resolve_numpy_dtype(dtype) if dtype is not None else a.dtype
        a_np = a.astype(arr_dtype, copy=False)
        b_np = b.astype(arr_dtype, copy=False)
        peft_a = _cast_output(a_np.T, arr_dtype)
        b_t = b_np.T
        if fold_scale:
            b_t = b_t * np.asarray(float(scale), dtype=arr_dtype)
        peft_b = _cast_output(b_t, arr_dtype)
        peft_state[mlx_key_to_peft_key(f"{base}.lora_a", peft_prefix)] = peft_a
        peft_state[mlx_key_to_peft_key(f"{base}.lora_b", peft_prefix)] = peft_b
    return peft_state


def peft_lora_to_mlx(
    peft_tensors: dict[str, Any],
    *,
    scale: float = 1.0,
    unfold_scale: bool = True,
    rank: Optional[int] = None,
    dtype: Any = None,
    peft_prefix: str = DEFAULT_PEFT_PREFIX,
) -> dict[str, np.ndarray]:
    """Inverse of `mlx_lora_to_peft`: transpose shapes and (optionally) divide scale back out."""
    if unfold_scale and abs(float(scale)) < 1e-12:
        raise ValueError("Cannot unfold scale=0")
    mlx_state: dict[str, np.ndarray] = {}
    bases = _paired_lora_bases(peft_tensors, ".lora_A.weight", ".lora_B.weight")
    for prefix_base in bases:
        a = _to_numpy(peft_tensors[f"{prefix_base}.lora_A.weight"], None)
        b = _to_numpy(peft_tensors[f"{prefix_base}.lora_B.weight"], None)
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(
                f"Expected 2D lora_A/lora_B for {prefix_base}: got {a.shape}, {b.shape}"
            )
        if a.shape[0] != b.shape[1]:
            raise ValueError(
                f"Rank mismatch for {prefix_base}: lora_A={tuple(a.shape)}, lora_B={tuple(b.shape)}"
            )
        if rank is not None and (a.shape[0] != rank or b.shape[1] != rank):
            raise ValueError(
                f"Rank mismatch for {prefix_base}: lora_A={tuple(a.shape)}, lora_B={tuple(b.shape)}, "
                f"config rank={rank}"
            )
        arr_dtype = _resolve_numpy_dtype(dtype) if dtype is not None else a.dtype
        a_np = a.astype(arr_dtype, copy=False)
        b_np = b.astype(arr_dtype, copy=False)
        mlx_a = _cast_output(a_np.T, arr_dtype)
        b_t = b_np.T
        if unfold_scale:
            b_t = b_t / np.asarray(float(scale), dtype=arr_dtype)
        mlx_b = _cast_output(b_t, arr_dtype)
        mlx_a_key = peft_key_to_mlx_key(f"{prefix_base}.lora_A.weight", peft_prefix)
        mlx_b_key = peft_key_to_mlx_key(f"{prefix_base}.lora_B.weight", peft_prefix)
        mlx_state[mlx_a_key] = mlx_a
        mlx_state[mlx_b_key] = mlx_b
    return mlx_state


# Natural aliases used by callers / specs
mlx_state_to_peft_state = mlx_lora_to_peft
peft_state_to_mlx_state = peft_lora_to_mlx
convert_mlx_lora_state_to_peft = mlx_lora_to_peft
convert_peft_lora_state_to_mlx = peft_lora_to_mlx


# ─── Full Lobe Conversion Helpers (NumPy default, optional torch) ────────────


def convert_mlx_lobe_to_peft(
    lobe_dir: Path,
    out_dir: Path,
    base_model_name_or_path: str = "",
    dtype: Any = np.float32,
    peft_prefix: str = DEFAULT_PEFT_PREFIX,
    base_num_layers: int = 40,
    backend: str = "numpy",
) -> dict[str, Any]:
    """Convert a Living Mind lobe directory to a standard PEFT adapter directory."""
    lobe_dir = Path(lobe_dir)
    out_dir = Path(out_dir)
    adapter_dir = lobe_dir / "adapters"
    weight_path = adapter_weight_path(adapter_dir)
    if weight_path is None:
        raise FileNotFoundError(f"No adapter weights found in {adapter_dir}")
    cfg_path = adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if cfg.get("fine_tune_type", "lora") != "lora":
        raise ValueError("Only fine_tune_type='lora' is handled by this conversion path")
    lora_params = cfg.get("lora_parameters", {})
    rank = int(lora_params.get("rank", 16))
    scale = float(lora_params.get("scale", 2.0))

    if backend == "torch":
        torch = _import_torch()
        target_dtype = torch.bfloat16 if dtype in (np.float32, np.float16, "float32", "float16", None) else dtype
        tensors = load_cartridge_tensors_torch(adapter_dir, dtype=target_dtype, device="cpu")
        peft_state: dict[str, Any] = {}
        bases = sorted(k[: -len(".lora_a")] for k in tensors if k.endswith(".lora_a"))
        for base in bases:
            a_key = f"{base}.lora_a"
            b_key = f"{base}.lora_b"
            if b_key not in tensors:
                raise KeyError(f"Missing lora_b for {base}")
            a = tensors[a_key].T.contiguous()
            b = tensors[b_key].T.contiguous() * scale
            if a.shape[0] != rank or b.shape[1] != rank:
                raise ValueError(
                    f"Rank mismatch for {base}: lora_A={tuple(a.shape)}, lora_B={tuple(b.shape)}, "
                    f"config rank={rank}"
                )
            peft_state[mlx_key_to_peft_key(a_key, peft_prefix)] = a
            peft_state[mlx_key_to_peft_key(b_key, peft_prefix)] = b
        out_dir.mkdir(parents=True, exist_ok=True)
        from safetensors.torch import save_file as save_torch_file

        save_torch_file(peft_state, str(out_dir / "adapter_model.safetensors"))
        n_tensors = len(peft_state)
    else:
        tensors = load_cartridge_tensors(adapter_dir, dtype=dtype)
        peft_state = mlx_lora_to_peft(
            tensors,
            scale=scale,
            fold_scale=True,
            rank=rank,
            dtype=dtype,
            peft_prefix=peft_prefix,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        _save_safetensors_numpy(peft_state, str(out_dir / "adapter_model.safetensors"))
        n_tensors = len(peft_state)

    n_layers = int(cfg.get("num_layers", 16))
    total_layers = int(cfg.get("base_num_layers", base_num_layers))
    cfg_out = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_name_or_path,
        "r": rank,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "target_modules": list(lora_params.get("keys", [])),
        "layers_to_transform": list(range(total_layers - n_layers, total_layers)),
        "base_config_model_field": cfg.get("model", ""),
        "source_weight_file": weight_path.name,
        "source_scale": scale,
        "base_model_key_prefix": peft_prefix + "model.",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")
    return {
        "out_dir": str(out_dir),
        "tensors": n_tensors,
        "rank": rank,
        "scale": scale,
        "source": str(weight_path),
    }


def convert_peft_to_mlx_lobe(
    peft_dir: Path,
    out_dir: Path,
    *,
    peft_prefix: str = DEFAULT_PEFT_PREFIX,
    dtype: Any = np.float16,
    keep_fp16: bool = False,
) -> dict[str, Any]:
    """Convert a PEFT adapter directory back into a Living Mind INT8 lobe adapter directory."""
    peft_dir = Path(peft_dir)
    out_dir = Path(out_dir)
    cfg_path = peft_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    model_path = peft_dir / "adapter_model.safetensors"
    if not model_path.exists():
        raise FileNotFoundError(f"No adapter weights found in {peft_dir}")
    peft_tensors = _load_safetensors_numpy(str(model_path))
    rank = int(cfg.get("r", 0)) or None
    scale = float(cfg.get("source_scale", 1.0) or 1.0)
    mlx_state = peft_lora_to_mlx(
        peft_tensors,
        scale=scale,
        unfold_scale=True,
        rank=rank,
        dtype=dtype,
        peft_prefix=peft_prefix,
    )
    adapter_dir = out_dir / "adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    save_info = save_cartridge_int8(mlx_state, adapter_dir, keep_fp16=keep_fp16)
    keys = list(cfg.get("target_modules", []))
    n_layers = int(cfg.get("num_layers", 16))
    total = int(cfg.get("base_num_layers", 40))
    mlx_cfg = {
        "book_id": out_dir.name,
        "fine_tune_type": "lora",
        "is_moe": any("shared_expert" in k for k in keys),
        "lora_parameters": {
            "rank": int(rank or 16),
            "scale": scale,
            "dropout": 0.0,
            "keys": keys,
        },
        "num_layers": n_layers,
        "base_num_layers": total,
        "training_method": "portable_peft_import",
        "weight_format": "int8_per_channel",
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(mlx_cfg, indent=2), encoding="utf-8")
    return {
        "out_dir": str(out_dir),
        "tensors": len(mlx_state),
        "rank": int(rank or 16),
        "scale": scale,
        "path": save_info["path"],
    }
