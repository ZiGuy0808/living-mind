# Living Mind → CUDA / PyTorch / PEFT Compatibility Specification

**Track:** W106 (Wave 1 Durability & Proof Pack)
**Audit date:** 2026-01-01
**Status:** Implementation-ready specification grounded in the current repository source and artifacts. Wave 1 was executed on **CPU only (0.0 GB GPU)**; no CUDA kernel, PyTorch model, or vLLM engine was run in Wave 1.

## 0. Source of Truth Audited

This specification was derived from these files and symbols:

| File | Verified symbols and fields |
| :--- | :--- |
| `living_mind/cartridge_codec.py` | `ANCHOR_LAYERS_QWEN4 = (27, 31, 33, 35)`, `adapter_weight_path`, `has_sealed_adapter`, `adapter_size_mb`, `save_cartridge_int8`, `load_cartridge_tensors`, `extract_spectral_signature`, `compute_pairwise_overlap_matrix`, `orthogonal_gain_normalize`, `gram_vp_normalize`, `merge_cartridges_knots_ties_fast` |
| `living_mind/brain.py` | `LivingBrain` (`ensure_loaded`, `status`, `reset_to_base`, `activate_lobes`, `generate_text`, `generate_hybrid`, `generate_multiphase`, `inspect_lobe_weights`, `active_architecture_xray`, `fuse_lobe_permanently`), `strip_adapter_layers`, `enable_training_grad_checkpoint`, `infer_lobe_domain_type` |
| `living_mind/config.py` | `StudyConfig`, `StudyConfig.resolved_keys(is_moe=bool)`, `DEFAULT_MODEL_ID`, `LOBES_DIR`, `FUSED_DIR`, `DATA_DIR` |
| `living_mind/gpu_lease.py` | `OneModelGPULease`, `GPU_LEASE_FILE`, `GPU_STATE_FILE`, `acquire(role, model_id, timeout_s, on_before_acquire, on_after_release)`, `flush_metal_gpu`, `current_holder` |
| `living_mind/factory_trainer.py` | `train_cartridge_lobe`-style writer of `adapter_config.json` and caller of `save_cartridge_int8(flat_params, adapter_dir, keep_fp16=False)` and `extract_spectral_signature(adapter_dir)` |
| `living_mind/study_engine.py` | `StudyConfig(rank=24, scale=1.6, num_layers=24)` defaults, `linear_to_lora_layers(model, num_layers, lora_params, use_dora=False)`, INT8 packing path |
| Installed `mlx_lm.tuner.lora.LoRALinear` | `__init__` creates `lora_a` with shape `(input_dims, r)` and `lora_b` with shape `(r, output_dims)`; `__call__` is `y = self.linear(x); z = (self.dropout(x) @ self.lora_a) @ self.lora_b; return y + (self.scale * z).astype(x.dtype)` |
| Installed `mlx_lm.tuner.utils.linear_to_lora_layers` | Wraps only the last `max(num_layers, 0)` layers using the exact module suffix keys in `lora_parameters["keys"]` |

Artifact paths in this document are repository-relative. The `model` field inside existing `adapter_config.json` files is a local absolute path on the training host; treat it as an opaque metadata string and do not commit or hardcode it.

---

## 1. On-Disk Lobe and Cartridge Format

### 1.1 Directory layout

```text
<LOBES_DIR>/<book_id>/
  adapters/
    adapter_config.json          # MLX/study metadata (always present for sealed lobes)
    adapters.int8.safetensors    # preferred weight file when present
    adapters.safetensors         # fallback FP16/BF16/FP32 weight file
  spectral_sig.npz               # optional, written by extract_spectral_signature
  router_protos.npz              # optional, router metadata used by other modules
```

`adapter_weight_path(adapter_dir: Path)` returns, in priority order:

1. `adapter_dir / "adapters.int8.safetensors"` if it exists;
2. `adapter_dir / "adapters.safetensors"` if it exists;
3. `None`.

`has_sealed_adapter(lobe_dir: Path)` calls `adapter_weight_path(lobe_dir / "adapters") is not None`. `adapter_size_mb(lobe_dir: Path)` returns the active weight file size rounded to 2 decimal MiB, or `0.0` when no weight file exists.

### 1.2 `adapter_config.json` fields read by the code

Verified from real lobes in `data_qwen4/lobes` (all 43 lobed directories were inspected on CPU):

```json
{
  "book_id": "coding_python_algorithms",
  "display_name": "Python & Algorithms Specialist Cartridge (pytest-Verified)",
  "domain": "coding_engineering",
  "subdomain": "coding/python_algorithms",
  "fine_tune_type": "lora",
  "is_moe": true,
  "model": "<base_model_id>",
  "num_layers": 16,
  "training_method": "v4_stream_packed_orpo_int8",
  "weight_format": "int8_per_channel",
  "lora_parameters": {
    "rank": 16,
    "scale": 2.0,
    "dropout": 0.05,
    "keys": [
      "mlp.shared_expert.gate_proj",
      "mlp.shared_expert.up_proj",
      "mlp.shared_expert.down_proj",
      "self_attn.q_proj",
      "self_attn.k_proj",
      "self_attn.v_proj",
      "self_attn.o_proj"
    ]
  }
}
```

Fields consumed by `cartridge_codec.py` and `brain.py`:

| Field | Consumer | Meaning |
| :--- | :--- | :--- |
| `lora_parameters.rank` | `extract_spectral_signature`, `brain.activate_lobes`, `merge_cartridges_knots_ties_fast` callers, `inspect_lobe_weights` | LoRA rank `r`; must match tensor rank axes |
| `lora_parameters.scale` | `extract_spectral_signature`, `brain.activate_lobes`, `inspect_lobe_weights`, `merge_cartridges_knots_ties_fast` callers | Direct MLX LoRA multiplier; default `2.0`; **not** PEFT `alpha / r` |
| `lora_parameters.keys` | `inspect_lobe_weights` reporting, training target selection | Layer-relative module suffixes adapted by LoRA |
| `num_layers` | `brain.activate_lobes`, `inspect_lobe_weights` | Number of final decoder layers (or layer blocks) that receive LoRA layers |
| `fine_tune_type` | `brain.activate_lobes` | `"lora"` or `"dora"`; every inspected sealed lobe is `"lora"` |
| `is_moe` | metadata | True for Qwen4/35B MoE lobes (`mlp.shared_expert.*` + `self_attn.*`); False for dense `mlp.*` lobes |
| `model` | metadata | Training base model identifier or host path; not used for tensor math |

Observed distribution across the 43 lobes in `data_qwen4/lobes`:

- `fine_tune_type`: all `"lora"`.
- `lora_parameters.rank`: `16` × 24, `8` × 12, `32` × 4, `4` × 2, `24` × 1.
- `lora_parameters.scale`: `2.0` × 42, `1.6` × 1 (`the_chronicles_of_aethelgard`, `rank=24`).
- `num_layers`: `16` × 42, `24` × 1 (`the_chronicles_of_aethelgard`).
- Weight files: 13 lobes store only `adapters.int8.safetensors`; 30 lobes store only `adapters.safetensors`; 0 lobes store both at the time of the audit.

### 1.3 Exact tensor naming

MLX linear LoRA tensors use these key suffixes:

```text
<base module path>.lora_a     shape (input_dims, r)
<base module path>.lora_b     shape (r, output_dims)
```

For Qwen4 MoE lobes (the current default `data_qwen4` artifacts), the base module path is:

```text
model.layers.<layer_index>.<module_suffix>
```

where `module_suffix` is one of the seven keys in `StudyConfig.resolved_keys(is_moe=True)`:

```text
mlp.shared_expert.gate_proj
mlp.shared_expert.up_proj
mlp.shared_expert.down_proj
self_attn.q_proj
self_attn.k_proj
self_attn.v_proj
self_attn.o_proj
```

For dense models (`StudyConfig.resolved_keys(is_moe=False)`), the MLP suffix is `mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`; self-attention suffixes are identical. Legacy dense artifacts in `data/lobes/` use the prefix `language_model.model.layers.<layer_index>.<module_suffix>` (for example `language_model.model.layers.16.mlp.gate_proj.lora_a`, shape `(2560, 8)`), so a converter must accept both prefixes and map them to the target HF module path.

Verified Qwen4 MoE shapes from `data_qwen4/lobes/kjv_01_pentateuch/adapters/adapters.safetensors` (`r=16`, `num_layers=16`, layers `24..39`):

| Module suffix | `lora_a` shape `(d_in, r)` | `lora_b` shape `(r, d_out)` | Adapts which layers in that lobe |
| :--- | :---: | :---: | :--- |
| `mlp.shared_expert.gate_proj` | `(2048, 16)` | `(16, 512)` | all 16 (`24..39`) |
| `mlp.shared_expert.up_proj` | `(2048, 16)` | `(16, 512)` | all 16 (`24..39`) |
| `mlp.shared_expert.down_proj` | `(512, 16)` | `(16, 2048)` | all 16 (`24..39`) |
| `self_attn.q_proj` | `(2048, 16)` | `(16, 8192)` | only full-attention layers (`27, 31, 35, 39`) |
| `self_attn.k_proj` | `(2048, 16)` | `(16, 512)` | only full-attention layers (`27, 31, 35, 39`) |
| `self_attn.v_proj` | `(2048, 16)` | `(16, 512)` | only full-attention layers (`27, 31, 35, 39`) |
| `self_attn.o_proj` | `(4096, 16)` | `(16, 2048)` | only full-attention layers (`27, 31, 35, 39`) |

The 16-layer adapter therefore writes `128` tensors (`64` projections × `lora_a`/`lora_b`) when stored as FP32/FP16; the INT8 representation writes `256` keys (`64 × 2 × (.__q + .__s)`). The 24-layer `the_chronicles_of_aethelgard` adapter (`layers 16..39`, `r=24`) has 6 full-attention layers (`19, 23, 27, 31, 35, 39`), giving 96 adapted projections (`24 × 3 + 6 × 4`), 192 `lora_a`/`lora_b` tensors, and 384 stored INT8 keys (192 `.__q` plus 192 `.__s`).

`mlx_lm.tuner.utils.linear_to_lora_layers` wraps the **last** `max(num_layers, 0)` entries of `model.layers` and only modules whose relative name is in `lora_parameters["keys"]`. On a 40-layer Qwen4 model, `num_layers=16` means layers `24..39` inclusive; `num_layers=24` means layers `16..39` inclusive.

### 1.4 Measured adapter sizes and dequantized footprints

Measured on CPU from the checked-in local artifacts (`.venv` NumPy/safetensors):

| Lobe | Stored format | Stored file (MiB) | Tensor params | BF16/FP16 dequantized (MiB) | FP32 dequantized (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `coding_python_algorithms` (`r=16`) | `adapters.int8.safetensors` | `3.437` | `3,342,336` | `6.375` | `12.750` |
| `critic_stem_steps` (`r=4`) | `adapters.int8.safetensors` | `1.044` | `835,584` | `1.594` | `3.188` |
| `the_chronicles_of_aethelgard` (`r=24`) | `adapters.int8.safetensors` | `7.547` | `7,520,256` | `14.344` | `28.688` |
| `academic_physics` (`r=16`) | `adapters.safetensors` | `12.764` | `3,342,336` | `6.375` | `12.750` |
| `kjv_master_knots_r32` (`r=32`) | `adapters.safetensors` | `12.764` | `6,684,672` | `12.750` | `25.500` |

The `academic_physics` file is FP32 on disk (`3,342,336 × 4 bytes ≈ 12.750 MiB` plus safetensors header); `kjv_master_knots_r32` is FP16 on disk (`6,684,672 × 2 bytes ≈ 12.750 MiB`). `load_cartridge_tensors(adapter_dir, dtype=mx.bfloat16)` converts either to the requested runtime dtype.

### 1.5 MLX forward and scaling semantics

From the installed `mlx_lm.tuner.lora.LoRALinear.__call__`:

```python
def __call__(self, x):
    y = self.linear(x)
    z = (self.dropout(x) @ self.lora_a) @ self.lora_b
    return y + (self.scale * z).astype(x.dtype)
```

For a single adapted projection:

```text
Delta_y = scale * ((x @ lora_a) @ lora_b)
```

where `lora_a` is `(d_in, r)` and `lora_b` is `(r, d_out)`. There is **no division by rank**; `scale` is a direct multiplier. `dropout` is training-only (all sealed inference paths call `model.eval()`).

PyTorch/PEFT mapping of the exact same update:

```text
PEFT lora_A.weight shape (r, d_in)  ==  lora_a.T
PEFT lora_B.weight shape (d_out, r) ==  lora_b.T
PEFT computes:  y + (lora_alpha / r) * ((x @ lora_A.weight.T) @ lora_B.weight.T)
Substitute:    lora_A.weight = lora_a.T
               lora_B.weight = scale * lora_b.T
               lora_alpha    = r
Result:        y + 1.0 * x @ lora_a @ (scale * lora_b) == MLX Delta_y
```

Folding `scale` into `lora_B.weight` and setting `lora_alpha = r` is the recommended conversion. It is exact for floating-point `scale` values such as `1.6` (which cannot be represented as an integer `lora_alpha = r * scale` without rounding) and avoids relying on integer type constraints in PEFT config validation.

---

## 2. Per-Channel INT8 Packing and Unpacking

### 2.1 Exact packing algorithm (`save_cartridge_int8`)

`save_cartridge_int8(tensors: dict[str, Any], adapter_dir: Path, keep_fp16: bool = False)` performs:

1. Creates `adapter_dir` with `mkdir(parents=True, exist_ok=True)`.
2. For every key/value in `tensors`, converts value to MLX `float32`, then to NumPy `float32`:
   `np_arr = np.asarray(arr.astype(mx.float32))`.
3. If `np_arr.ndim >= 2 and np_arr.size >= 64`:
   - Computes per-row max absolute value along the **last axis**: `max_abs = np.max(np.abs(np_arr), axis=-1, keepdims=True)`.
   - Computes scale: `scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float16)`.
   - Quantizes using the **float32 value of that fp16 scale**: `q = np.clip(np.rint(np_arr / scale.astype(np.float32)), -127, 127).astype(np.int8)`.
   - Writes two safetensors keys: `f"{k}.__q"` as `int8` and `f"{k}.__s"` as `float16` with shape `(*leading_dims, 1)` matching the leading dimensions of the tensor.
4. Otherwise (rank below 2 or fewer than 64 elements), stores `f"{k}"` directly as MLX `float16`.
5. Saves to `adapter_dir / "adapters.int8.safetensors"` via `mx.save_safetensors(str(out_int8), packed)`.
6. If `keep_fp16` is false and `adapter_dir / "adapters.safetensors"` exists, deletes the FP16 file.
7. Returns `{"path": str(out_int8), "format": "int8_per_channel", "size_mb": round(bytes / 1024**2, 2), "pack_ms": round(ms, 1)}`.

**Terminology note:** The code calls this `"int8_per_channel"`, but the actual quantization axis is the **last tensor axis**; each row along that axis shares one fp16 scale. For `lora_a (d_in, r)` this is per input row across rank; for `lora_b (r, d_out)` this is per rank row across output channels. A PyTorch implementation must preserve this exact axis, not reinterpret it as per-output-channel quantization of a transposed weight.

### 2.2 Exact unpacking algorithm (`load_cartridge_tensors`)

`load_cartridge_tensors(adapter_dir: Path, dtype: Any = None)` defaults `target_dtype = mx.bfloat16` when `dtype is None`.

- If `adapters.int8.safetensors` exists:
  1. `raw = mx.load(str(p_int8))`.
  2. For each key `k, v`:
     - If `k.endswith(".__q")`: `base = k[:-4]`; `s = raw[f"{base}.__s"].astype(target_dtype)`; `out[base] = v.astype(target_dtype) * s`.
     - Else if `k.endswith(".__s")`: skip.
     - Else: `out[k] = v.astype(target_dtype)` (covers small FP16 fallback tensors written without `.__q`).
  3. Returns `out` keyed by original base tensor names.
- Else if `adapters.safetensors` exists: load every key and cast to `target_dtype`.
- Else raise `FileNotFoundError(f"No adapter weights found in {adapter_dir}")`.

Important details for a PyTorch port:

- The scale must be cast to the same target dtype as `q` before multiplication; this matches `v.astype(target_dtype) * s`.
- The stored scale is `float16`; when `target_dtype` is `bfloat16`, cast `float16 -> bfloat16` first, then multiply, rather than computing in `float32` and casting at the end.
- `.__s` tensors are metadata for their paired `.__q`; they must never appear as adapter tensors.
- A missing `__s` for an existing `__q` must raise an error rather than silently produce zeros.
- The threshold check `np_arr.ndim >= 2 and np_arr.size >= 64` applies at save time; unpack must support both INT8-quantized keys and non-quantized FP16 keys in the same file.

### 2.3 PyTorch INT8 unpack reference implementation

```python
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from safetensors.torch import load_file


def adapter_weight_path_torch(adapter_dir: Path) -> Optional[Path]:
    p_int8 = adapter_dir / "adapters.int8.safetensors"
    if p_int8.exists():
        return p_int8
    p_fp = adapter_dir / "adapters.safetensors"
    if p_fp.exists():
        return p_fp
    return None


def unpack_mlx_cartridge(
    path: Path,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Unpack MLX per-row INT8 or FP16 adapters into dequantized PyTorch tensors."""
    raw = load_file(str(path), device="cpu")
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if k.endswith(".__q"):
            base = k[: -len(".__q")]
            s_key = f"{base}.__s"
            if s_key not in raw:
                raise KeyError(f"INT8 tensor {k} has no matching scale {s_key}")
            q = v.to(dtype)
            s = raw[s_key].to(dtype)
            expected_scale_shape = tuple(q.shape[:-1]) + (1,)
            if tuple(s.shape) != expected_scale_shape:
                raise ValueError(
                    f"Scale shape mismatch for {base}: got {tuple(s.shape)}, expected {expected_scale_shape}"
                )
            out[base] = (q * s).to(device)
        elif k.endswith(".__s"):
            continue
        else:
            out[k] = v.to(dtype).to(device)
    return out


def load_cartridge_tensors_torch(
    adapter_dir: Path,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    path = adapter_weight_path_torch(adapter_dir)
    if path is None:
        raise FileNotFoundError(f"No adapter weights found in {adapter_dir}")
    return unpack_mlx_cartridge(path, dtype=dtype, device=device)
```

### 2.4 PyTorch-native INT8 packing (for CUDA-trained adapters)

When Wave 2 trains adapters directly in PyTorch, the packer must produce the same on-disk format so existing `spectral_sig.npz`, router metadata, and MLX loaders remain compatible. This reproduces the exact steps and key naming:

```python
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file


def save_cartridge_int8_torch(
    tensors: dict[str, torch.Tensor],
    adapter_dir: Path,
    keep_fp16: bool = False,
    fp16_name: str = "adapters.safetensors",
) -> dict[str, object]:
    import time

    adapter_dir.mkdir(parents=True, exist_ok=True)
    packed: dict[str, torch.Tensor] = {}
    t0 = time.perf_counter()
    for k, tensor in tensors.items():
        arr = tensor.detach().to(device="cpu", dtype=torch.float32).numpy()
        if arr.ndim >= 2 and arr.size >= 64:
            max_abs = np.max(np.abs(arr), axis=-1, keepdims=True)
            scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float16)
            q = np.clip(np.rint(arr / scale.astype(np.float32)), -127, 127).astype(np.int8)
            packed[f"{k}.__q"] = torch.from_numpy(q)
            packed[f"{k}.__s"] = torch.from_numpy(scale)
        else:
            packed[k] = torch.from_numpy(arr.astype(np.float16))
    out_path = adapter_dir / "adapters.int8.safetensors"
    save_file(packed, str(out_path))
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
```

Validate with this exact unpack/pack round-trip test on existing artifacts: unpack a known INT8 lobe with `unpack_mlx_cartridge`, repack with `save_cartridge_int8_torch`, and confirm the `.__q` and `.__s` arrays are byte-identical to the source file.

### 2.5 CPU verification performed in Wave 1

Torch, PEFT, and vLLM are not installed in the Wave 1 `.venv` (`torch False`, `peft False`, `vllm False`), so the PyTorch snippets above were syntax-audited but not executed in Wave 1. The unpack formula was verified with NumPy against the actual repository artifacts:

```text
coding_python_algorithms INT8 q=128 s=128 params=3342336 rows=115712 file_MiB=3.437 bf16_MiB=6.375 fp32_MiB=12.75
critic_stem_steps INT8 q=128 s=128 params=835584 rows=114944 file_MiB=1.044 bf16_MiB=1.594 fp32_MiB=3.188
the_chronicles_of_aethelgard INT8 q=192 s=192 params=7520256 rows=174336 file_MiB=7.547 bf16_MiB=14.344 fp32_MiB=28.688
academic_physics FP keys=128 params=3342336 file_MiB=12.764 bf16_MiB=6.375
kjv_master_knots_r32 FP keys=128 params=6684672 file_MiB=12.764 bf16_MiB=12.75
unpacked keys 128 sample max 0.04320836067199707
model.layers.24.mlp.shared_expert.down_proj.lora_a.__s (512, 1) float16
model.layers.24.mlp.shared_expert.down_proj.lora_b.__s (16, 1) float16
model.layers.24.mlp.shared_expert.gate_proj.lora_a.__s (2048, 1) float16
model.layers.24.mlp.shared_expert.gate_proj.lora_b.__s (16, 1) float16
```

---

## 3. PyTorch / PEFT Conversion and Hot-Swap Hook

### 3.1 Tensor and config mapping table

| MLX / cartridge concept | PyTorch / PEFT / vLLM representation | Exact rule |
| :--- | :--- | :--- |
| `adapters.int8.safetensors` (`.__q`, `.__s`) | dequantized `adapter_model.safetensors` | `unpack_mlx_cartridge(path, dtype=target_dtype)`; see Section 2.3 |
| `adapters.safetensors` (FP16/BF16/FP32) | dequantized `adapter_model.safetensors` | cast to target dtype; no quantization metadata |
| `k.lora_a` shape `(d_in, r)` | `base_model.model.<k_without_suffix>.lora_A.weight` shape `(r, d_in)` | transpose `A.T` |
| `k.lora_b` shape `(r, d_out)` | `base_model.model.<k_without_suffix>.lora_B.weight` shape `(d_out, r)` | transpose and fold scale: `B.T * scale` |
| `lora_parameters.rank` | `LoraConfig.r` | same integer `r` |
| `lora_parameters.scale` | folded into `lora_B.weight`, with `lora_alpha = r` | exact `scale * x @ A @ B` |
| `lora_parameters.keys` | PEFT `target_modules` | use suffixes; verify every converted key matches exactly one target module |
| `num_layers` | PEFT `layers_to_transform` | wrap last `num_layers` decoder layers only |
| `fine_tune_type: "lora"` | PEFT LoRA | all 43 audited lobes are standard LoRA |
| `fine_tune_type: "dora"` | PEFT DoRA (`use_dora=True`) | supported by `brain.py`; no audited lobe uses it |
| `lora_parameters.dropout` | `lora_dropout` for training; `0.0` at inference | inference ignores dropout; preserve value for training configs |
| `model.layers.*` prefix | HF/PEFT module prefix | MLX text keys map to `base_model.model.` + MLX key; verify against `base_model.state_dict()` |
| `language_model.model.layers.*` legacy prefix | target-dependent | inspect HF module paths and map or strip only after verifying the base architecture |

### 3.2 PEFT key conversion reference

```python
from __future__ import annotations

from pathlib import Path
import json

import torch
from safetensors.torch import save_file

from living_mind.cuda_peft_codec import adapter_weight_path_torch, unpack_mlx_cartridge


def mlx_key_to_peft_key(mlx_key: str, peft_prefix: str = "base_model.model.") -> str:
    if mlx_key.endswith(".lora_a"):
        return peft_prefix + mlx_key[: -len(".lora_a")] + ".lora_A.weight"
    if mlx_key.endswith(".lora_b"):
        return peft_prefix + mlx_key[: -len(".lora_b")] + ".lora_B.weight"
    raise ValueError(f"Unsupported adapter key: {mlx_key}")


def convert_mlx_lobe_to_peft(
    lobe_dir: Path,
    out_dir: Path,
    base_model_name_or_path: str,
    dtype: torch.dtype = torch.bfloat16,
    peft_prefix: str = "base_model.model.",
) -> dict[str, object]:
    adapter_dir = lobe_dir / "adapters"
    weight_path = adapter_weight_path_torch(adapter_dir)
    if weight_path is None:
        raise FileNotFoundError(f"No adapter weights found in {adapter_dir}")
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    if cfg.get("fine_tune_type", "lora") != "lora":
        raise ValueError("Only fine_tune_type='lora' is handled by this conversion path")
    lora_params = cfg.get("lora_parameters", {})
    rank = int(lora_params.get("rank", 16))
    scale = float(lora_params.get("scale", 2.0))
    tensors = unpack_mlx_cartridge(weight_path, dtype=dtype, device="cpu")

    peft_state: dict[str, torch.Tensor] = {}
    a_bases = sorted(k[: -len(".lora_a")] for k in tensors if k.endswith(".lora_a"))
    for base in a_bases:
        a_key = f"{base}.lora_a"
        b_key = f"{base}.lora_b"
        if b_key not in tensors:
            raise KeyError(f"Missing lora_b for {base}")
        a = tensors[a_key].T.contiguous()
        b = (tensors[b_key].T.contiguous() * scale)
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(
                f"Rank mismatch for {base}: lora_A={tuple(a.shape)}, lora_B={tuple(b.shape)}, config rank={rank}"
            )
        peft_state[mlx_key_to_peft_key(a_key, peft_prefix)] = a
        peft_state[mlx_key_to_peft_key(b_key, peft_prefix)] = b

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(peft_state, str(out_dir / "adapter_model.safetensors"))

    base_model_key_prefix = peft_prefix + "model."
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
        "layers_to_transform": list(
            range(
                int(cfg.get("base_num_layers", 40)) - int(cfg.get("num_layers", 16)),
                int(cfg.get("base_num_layers", 40)),
            )
        ),
        "base_config_model_field": cfg.get("model", ""),
        "source_weight_file": weight_path.name,
        "source_scale": scale,
        "base_model_key_prefix": base_model_key_prefix,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg_out, indent=2))
    return {
        "out_dir": str(out_dir),
        "tensors": len(peft_state),
        "rank": rank,
        "scale": scale,
        "source": str(weight_path),
    }
```

Notes for the Wave 2 implementation:

- Place the Section 2.3 functions (`adapter_weight_path_torch`, `unpack_mlx_cartridge`, `load_cartridge_tensors_torch`, `save_cartridge_int8_torch`) in `living_mind/cuda_peft_codec.py`; the function bodies and formulas above are complete.
- `base_num_layers` is not present in existing `adapter_config.json`; it is supplied as a conversion argument or looked up from the target HF model config. For Qwen4 40-layer bases it is `40`, yielding layers `24..39` for `num_layers=16`, matching the audited artifacts.
- PEFT `target_modules` suffix matching must be checked against the actual base model after `AutoModelForCausalLM.from_pretrained`. Match exact target module suffixes, then assert that the set of PEFT LoRA state-dict keys equals the converted key set and that no uninitialized extra LoRA module exists.
- PEFT `layers_to_transform` applies to layer indices in the target model's layer list; verify the resulting adapted layer set equals the layer indices found in the MLX tensor keys. If `layers_to_transform` does not produce the exact subset for a given `transformers`/`peft` version, use an explicit module-name regex covering exactly the observed layer indices.
- `base_model_name_or_path` must be a neutral identifier or an environment-provided path, never a hardcoded user path in committed code.
- For Turing-generation GPUs (no native BF16), use `dtype=torch.float16`; for Ampere/Ada/Hopper use `dtype=torch.bfloat16` to match the MLX `bfloat16` inference path.
- Preserve `source_scale` and `source_weight_file` only as metadata; PEFT ignores unknown config keys.

### 3.3 Exact MLX-compatible PyTorch LoRA module and swap protocol

For byte-for-byte equivalent behavior to `LivingBrain.activate_lobes` (especially simultaneous rank stacks), Wave 2 should implement a small `MlxCompatLoraLinear` wrapper rather than relying on PEFT weighted adapter mixing. This mirrors the MLX module and `brain.py` concatenation semantics exactly:

```python
from __future__ import annotations

import torch
import torch.nn as nn


class MlxCompatLoraLinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float):
        super().__init__()
        if lora_a.ndim != 2 or lora_b.ndim != 2:
            raise ValueError("Expected 2D lora_a and lora_b")
        if lora_a.shape[1] != lora_b.shape[0]:
            raise ValueError(f"Rank mismatch: lora_a={tuple(lora_a.shape)}, lora_b={tuple(lora_b.shape)}")
        if lora_a.shape[0] != base_layer.in_features or lora_b.shape[1] != base_layer.out_features:
            raise ValueError("LoRA shape does not match base linear dimensions")

        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        self.lora_a = nn.Parameter(lora_a.contiguous(), requires_grad=False)
        self.lora_b = nn.Parameter(lora_b.contiguous(), requires_grad=False)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base_layer(x)
        z = (x @ self.lora_a.to(x.dtype)) @ self.lora_b.to(x.dtype)
        return y + (self.scale * z).to(x.dtype)


def strip_torch_adapter_layers(model: nn.Module) -> nn.Module:
    """Replace MlxCompatLoraLinear modules with their frozen base layers."""
    replacements: list[tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if isinstance(module, MlxCompatLoraLinear):
            replacements.append((name, module.base_layer))
    for name, base_layer in replacements:
        parent_path, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, leaf, base_layer)
    return model


def rank_stack_lora_tensors(
    loaded: list[tuple[str, float, dict[str, torch.Tensor], dict]],
    base_scale: float,
) -> dict[str, torch.Tensor]:
    """Exact port of brain.py multi-lobe rank concatenation and lora_b scaling."""
    all_keys = sorted({k for _, _, tensors, _ in loaded for k in tensors})
    mixed: dict[str, torch.Tensor] = {}
    for key in all_keys:
        ref = next(tensors[key] for _, _, tensors, _ in loaded if key in tensors)
        leaf = key.rsplit(".", 1)[-1]
        if leaf == "lora_a":
            parts = []
            for (_, _, tensors, cfg) in loaded:
                if key in tensors:
                    parts.append(tensors[key])
                else:
                    r_i = int(cfg.get("lora_parameters", {}).get("rank", 16))
                    if ref.ndim == 3:
                        shape = (ref.shape[0], r_i, ref.shape[2])
                    else:
                        shape = (ref.shape[0], r_i)
                    parts.append(torch.zeros(shape, dtype=ref.dtype, device=ref.device))
            mixed[key] = torch.cat(parts, dim=1).contiguous()
        elif leaf == "lora_b":
            concat_dim = 2 if ref.ndim == 3 else 0
            parts = []
            for (_, alpha, tensors, cfg) in loaded:
                if key in tensors:
                    lobe_scale = float(cfg.get("lora_parameters", {}).get("scale", base_scale))
                    eff_alpha = float(alpha) * (lobe_scale / base_scale)
                    parts.append(tensors[key] * eff_alpha)
                else:
                    r_i = int(cfg.get("lora_parameters", {}).get("rank", 16))
                    if ref.ndim == 3:
                        shape = (ref.shape[0], ref.shape[1], r_i)
                    else:
                        shape = (r_i, ref.shape[1])
                    parts.append(torch.zeros(shape, dtype=ref.dtype, device=ref.device))
            mixed[key] = torch.cat(parts, dim=concat_dim).contiguous()
        elif leaf == "m":
            present = [(float(alpha), tensors[key]) for _, alpha, tensors, _ in loaded if key in tensors]
            wsum = sum(alpha for alpha, _ in present)
            if wsum <= 0.0:
                raise ValueError("DoRA magnitude weights sum to zero")
            mixed[key] = sum(t * (alpha / wsum) for alpha, t in present)
        else:
            mixed[key] = ref
    return mixed
```

The conversion of a single-lobe activation matches `brain.py` lines 242-268:

```python
def load_single_lobe_into_slot(
    model: nn.Module,
    lobe_dir: Path,
    alpha: float,
    base_scale: float,
    device: torch.device,
) -> None:
    """Attach one lobe at explicit alpha without retraining (single-lobe path)."""
    import json

    adapter_dir = lobe_dir / "adapters"
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    lora_scale = float(cfg.get("lora_parameters", {}).get("scale", base_scale))
    tensors = load_cartridge_tensors_torch(adapter_dir, dtype=torch.bfloat16, device=device)
    strip_torch_adapter_layers(model)
    a_bases = sorted(k[: -len(".lora_a")] for k in tensors if k.endswith(".lora_a"))
    for base_path in a_bases:
        base_layer = model.get_submodule(base_path)
        a = tensors[f"{base_path}.lora_a"]
        b = tensors[f"{base_path}.lora_b"] * float(alpha)
        parent_path, _, leaf = base_path.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, leaf, MlxCompatLoraLinear(base_layer, a, b, lora_scale))
    model.eval()
```

For multi-lobe activation, call `rank_stack_lora_tensors(loaded, base_scale)` and replace each adapted base module with `MlxCompatLoraLinear(base, mixed[key].lora_a, mixed[key].lora_b, base_scale)`. The exact identity is:

```text
A_mix = concat_along_rank_axis(A_1 through A_K)
B_mix = concat_along_rank_axis(B_i * alpha_i * (s_i / base_scale) for i in 1..K)
base_scale * x @ A_mix @ B_mix = sum over i of alpha_i * s_i * x @ A_i @ B_i
```

which is the invariant documented in `LivingBrain.activate_lobes`.

The remaining `brain.py` behaviors that the CUDA backend must preserve:

| `LivingBrain` method / behavior | CUDA/PyTorch equivalent |
| :--- | :--- |
| `ensure_loaded` loads base once | `AutoModelForCausalLM.from_pretrained(model_id, dtype=model_dtype)` once; cache model/tokenizer; record `load_time_s` |
| `status` fields: `model_id`, `loaded`, `load_time_s`, `active_signature`, `active_lobes`, `active_mem_mb`, `peak_mem_mb` | replace `mx.get_active_memory()/get_peak_memory()` with `torch.cuda.memory_allocated()` / `torch.cuda.max_memory_allocated()` divided by `1024**2` |
| `reset_to_base` strips adapters and clears cache | `strip_torch_adapter_layers(model)`, `model.eval()`, `torch.cuda.empty_cache()` |
| `activate_lobes` filters `w > 0.01` and `has_sealed_adapter(LOBES_DIR / bid)` | reuse `has_sealed_adapter` and `LOBES_DIR` unchanged |
| `activate_lobes` skips `strip` and returns `cache_hit: True` when canonical JSON signature of cleaned weights equals `_active_signature` | preserve canonical `json.dumps(clean_weights, sort_keys=True)` signature |
| Orthogonality normalization: `orthogonal_gain_normalize(clean_weights, LOBES_DIR)` unless `skip_normalize=True` | reuse existing CPU NumPy function unchanged; return `max_rho` |
| Single lobe with `abs(alpha - 1.0) < 1e-3` | direct load path; return `active_lobes`, `swap_ms`, `cache_hit: False` |
| Multi-lobe with `len >= 5 or total_rank > 64`: `merge_cartridges_knots_ties_fast(loaded_items, density=0.55, r_cap=36, base_scale=base_scale)` | port same NumPy math to produce torch weights; set `mixed_rank=36`, `composition="tsvm_procrustes_fast"` |
| Multi-lobe otherwise: rank concatenation, pad missing keys with zeros using each config rank, `eff_alpha = alpha * (lobe_scale / base_scale)` | `rank_stack_lora_tensors` above; return `mixed_rank=total_rank` |
| DoRA magnitude key `m` weighted by `alpha / sum(alpha)` | handled in `rank_stack_lora_tensors` |

### 3.4 PEFT-native hot-swap path

When the goal is standard PEFT/vLLM interoperability rather than exact simultaneous rank stacking, use the converted PEFT directories and pin the PEFT version in Wave 2. The standard calls to validate against that pinned version are:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained(base_model_name_or_path, device_map="cuda", torch_dtype="auto")
base.eval()
peft_model = PeftModel.from_pretrained(base, str(peft_cache / "kjv_01_pentateuch"), adapter_name="kjv_01_pentateuch", is_trainable=False)

# Add another converted lobe and switch: only one adapter is active for the forward call.
peft_model.load_adapter(str(peft_cache / "coding_python_algorithms"), adapter_name="coding_python_algorithms")
peft_model.set_adapter("coding_python_algorithms")

# Base-only forward:
with peft_model.disable_adapter():
    base_outputs = peft_model(**inputs)

# Remove an adapter to release its memory:
peft_model.delete_adapter("kjv_01_pentateuch")
```

PEFT adapter mixing APIs are not equivalent to `LivingBrain`'s exact rank stack or TSV-M merge. Use:
- single adapter at full strength for sequential `1.0` phases;
- the custom `MlxCompatLoraLinear` rank stack for simultaneous skills (`K` up to 4 with `total_rank <= 48` in `generate_hybrid` Fast Path A);
- a pre-merged r=36 KnOTS/TSV-M adapter for `K >= 5` or `total_rank > 64`.

### 3.5 vLLM hot-swap hook

vLLM consumes PEFT-format adapter directories (`adapter_config.json` + `adapter_model.safetensors`). The Wave 2 converter writes that layout in `convert_mlx_lobe_to_peft`. Pre-convert all lobes on CPU into a gitignored cache directory before starting vLLM, so GPU startup performs no NumPy/MLX dequantization.

Reference vLLM serving shape (pin the vLLM version and verify the engine method signatures against the installed version before relying on them):

```python
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

llm = LLM(
    model=base_model_name_or_path,
    enable_lora=True,
    max_lora_rank=36,
    max_loras=1,
    gpu_memory_utilization=0.85,
    max_model_len=4096,
)

request = LoRARequest(
    lora_name="coding_python_algorithms",
    lora_int_id=1,
    lora_path=str(peft_cache / "coding_python_algorithms"),
)
sampling = SamplingParams(temperature=0.05, max_tokens=320)
outputs = llm.generate([prompt], sampling, lora_request=request)
```

Hot-swap protocol for a single GPU:

1. Pre-convert every lobe to `peft_cache/<book_id>/` with `convert_mlx_lobe_to_peft`.
2. Start one vLLM engine with `max_loras=1`; this keeps at most one adapter resident in the GPU LoRA cache.
3. For each request, select at most one `LoRARequest`; for a different lobe, supply its pre-converted path or call the installed engine's runtime adapter add/remove methods (`add_lora`/`remove_lora` in the engine API of the pinned vLLM version) so the old adapter is evicted before loading the new one.
4. For multi-domain prompts, follow `brain.py`'s `generate_hybrid` dispatch: sequential isolated `1.0` requests per factual book, then a base or critic synthesis call; do not blend two factual-book adapters at `0.5/0.5`.
5. Validate on the target model that vLLM actually maps all seven target suffixes (`mlp.shared_expert.{gate,up,down}_proj`, `self_attn.{q,k,v,o}_proj`). Some vLLM releases restrict supported MoE LoRA target modules or adapter ranks; if any module is skipped, either raise `max_lora_rank`, update the adapter target list, or serve with the exact `MlxCompatLoraLinear` PyTorch prototype instead of vLLM.

vLLM considerations:

- `max_lora_rank=36` covers `r=4, 8, 16, 24, 32` and the merged `r_cap=36` output from `merge_cartridges_knots_ties_fast`.
- `max_loras=1` is the serving equivalent of the One-Model-at-a-Time discipline for adapters; it does not replace the process-level GPU lease for multiple processes.
- Set `gpu_memory_utilization` explicitly below 1.0; default vLLM preallocation can consume the headroom needed for transient adapter buffers on 12–24 GB cards.
- vLLM's PEFT loader expects the `adapter_model.safetensors` key spelling `lora_A.weight` / `lora_B.weight`; keep the `base_model.model.` prefix generated above or verify the loader's name-mapping behavior for the pinned version.

---

## 4. One-Model-at-a-Time VRAM Budget (12–24 GB NVIDIA GPUs)

### 4.1 Existing lease invariant and CUDA adaptation

`living_mind/gpu_lease.py` implements `OneModelGPULease` with:

- OS file lock `GPU_LEASE_FILE = DATA_DIR / "gpu_lease.lock"` via `fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)` with polling and timeout;
- JSON state `GPU_STATE_FILE = DATA_DIR / "gpu_lease_state.json"` containing `holder`, `model_id`, `pid`, `acquired_at`;
- context manager `acquire(role, model_id, timeout_s=120.0, on_before_acquire=None, on_after_release=None)`;
- release hook calling `self.flush_metal_gpu()`.

A CUDA backend must keep the same lock file and state schema so a Linux CUDA process and any local bridge cannot hold the GPU simultaneously. Because `OneModelGPULease.acquire` calls `self.flush_metal_gpu()`, a Wave 2 subclass can override the flush without changing the audited file:

```python
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch

from living_mind.gpu_lease import OneModelGPULease


class CudaOneModelLease(OneModelGPULease):
    """Same file-lock semantics as OneModelGPULease, with CUDA cache flushing."""

    @staticmethod
    def flush_metal_gpu() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


def cuda_memory_snapshot() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    device = torch.cuda.current_device()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return {
        "cuda_available": True,
        "device": torch.cuda.get_device_name(device),
        "allocated_mb": round(torch.cuda.memory_allocated(device) / (1024 * 1024), 1),
        "reserved_mb": round(torch.cuda.memory_reserved(device) / (1024 * 1024), 1),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1),
        "free_mb": round(free_bytes / (1024 * 1024), 1),
        "total_mb": round(total_bytes / (1024 * 1024), 1),
    }
```

Use `CudaOneModelLease().acquire(role="serve_living_mind", model_id=base_model_name_or_path)` around the entire model lifetime (one process owns the GPU), and call `torch.cuda.reset_peak_memory_stats()` after acquiring. Never start a training run while a vLLM or PyTorch server holds the same lock.

### 4.2 Budget model

```text
VRAM_total >= base_weights + kv_cache + activations + active_adapters + cuda_context + fragmentation
```

- **Base weights:** BF16/FP16 = `params × 2 bytes`; 4-bit quantized (NF4/GPTQ/AWQ) ≈ `params × 0.5 bytes` plus scales/zeros/group overhead, so budget conservatively `0.55–0.70 bytes/param`. For the Qwen4-35B-A3B class (35B total parameters), that is roughly `19–22 GB` for 4-bit weights. For Qwen3.5-4B class (4B parameters), 4-bit weights are roughly `2.2–3.0 GB`, BF16 roughly `8–9 GB`.
- **KV cache:** for full-attention layers only, `2 × L_full_attn × n_kv_heads × head_dim × dtype_bytes` per token. In the audited Qwen4 MoE lobes, `k_proj` and `v_proj` output dimension is `512` per adapted full-attention layer. At BF16/FP16 that is `2 × 10 × 512 × 2 = 20 KiB` per token if 10 full-attention layers are present (`160 MiB` at 8,192 tokens); GatedDeltaNet layers use compact state rather than token-linear KV. Measure the actual full-attention layer count from the selected base config; do not extrapolate from the 4 adapted layers in a 16-layer lobe.
- **Activations:** inference with batch 1 is usually tens to hundreds of MiB at short contexts; LoRA training with batch 1 and gradient checkpointing must be measured per sequence length. The repository uses `max_seq_length=640` for `StudyConfig` defaults and `1400` in `factory_trainer.py` defaults; W105 capacity runs may use longer tiers.
- **Active adapters:** measured BF16/FP16 dequantized footprints in Section 1.4: `1.59–14.34 MiB` for r=4..24; `r=32` FP16 `12.75 MiB`; merged `r_cap=36` is roughly `14–15 MiB` BF16 for the same module subset. A bank of 43 sleeping lobes stays on CPU/disk; only the active lobe(s) are dequantized to GPU.
- **CUDA context and allocator:** reserve `0.5–1.0 GB` for CUDA runtime, cuBLAS/cuDNN workspaces, and fragmentation; vLLM adds engine/KV-pool overhead and preallocates `gpu_memory_utilization × total`.

### 4.3 Recommended configurations by GPU size

Planning numbers below are conservative estimates derived from the formulas and measured adapter sizes; they must be confirmed with `nvidia-smi` and `cuda_memory_snapshot()` in Wave 2 before committing to a long run.

| GPU VRAM | Fits comfortably | Budget allocation | Not recommended |
| :--- | :--- | :--- | :--- |
| **12 GB** (RTX 3060 12GB, RTX 4070 12GB) | Qwen3.5-4B class 4-bit serving/training; W104 codebase LoRA, W105 capacity curve, W106 PyTorch/PEFT prototype | Base 4-bit `~2.5–3.0 GB`; KV/activations `~6–8 GB`; active adapters `≤15 MiB`; CUDA/fragmentation `~0.5–1.0 GB`; keep at least `1.5 GB` free during long-context runs | Qwen4-35B-A3B 4-bit (`~19–22 GB` weights alone) |
| **16 GB** (RTX 4060 Ti 16GB, RTX 4080 16GB) | Same as 12 GB with more context/training headroom | Base 4-bit `~2.5–3.0 GB`; up to `~11–12 GB` for KV/activations; BF16 4B only with short context and measured headroom | 35B 4-bit; simultaneous BF16 4B + long-context training |
| **24 GB** (RTX 3090, RTX 4090, RTX A5000) | Qwen3.5-4B class in BF16 or 4-bit; Qwen4-35B-A3B 4-bit for inference/eval if measured headroom is sufficient | 35B 4-bit `~19–22 GB`; leave `~2–4 GB` for KV, active adapter `≤15 MiB`, CUDA context, and fragmentation; use `gpu_memory_utilization=0.80–0.85`, short `max_model_len`, quantized/paged KV; 4B training runs have ample headroom | Running two base models or a vLLM server while training; full 35B BF16/FP16 weights; 35B LoRA training without measuring peak memory first |

Practical rules for all three tiers:

1. Serve one base model and one active adapter or one exact rank stack at a time; keep all other lobes on CPU in `adapters.int8.safetensors`.
2. Prefer Qwen3.5-4B 4-bit for W104/W105/W106 development on 12–24 GB; reserve 35B evaluation for a measured 24 GB configuration or a larger GPU.
3. For training on 12 GB, use 4-bit base, `batch_size=1`, gradient checkpointing (`enable_training_grad_checkpoint` analog), and only LoRA parameters trainable; AdamW states for `3.34M` r=16 parameters are small (`~40 MB` FP32 grads + moments) compared with base weights.
4. For vLLM, pin one process per GPU, set `max_loras=1`, `max_lora_rank=36`, and explicit `gpu_memory_utilization`; stop the engine before any training script acquires `CudaOneModelLease`.
5. After any swap or unload, call flush (`gc.collect()`, `torch.cuda.empty_cache()`, `torch.cuda.ipc_collect()`) and record `peak_allocated_mb` in the experiment JSON.

---

## 5. Portability Map for Every Audited Function

| Symbol | Existing behavior | CUDA/PyTorch port action |
| :--- | :--- | :--- |
| `adapter_weight_path`, `has_sealed_adapter`, `adapter_size_mb` | Pure `Path` operations, INT8 preferred over FP | Reuse unchanged |
| `save_cartridge_int8` | MLX save; exact `np.rint` quantization along last axis; fp16 scales; deletes FP file unless `keep_fp16` | Use `save_cartridge_int8_torch` with identical array math; validate byte-identical round trip |
| `load_cartridge_tensors` | MLX load; transparent INT8 dequant to `target_dtype`; default `mx.bfloat16` | Use `unpack_mlx_cartridge` / `load_cartridge_tensors_torch`; preserve dtype casting order |
| `extract_spectral_signature` | Loads tensors, uses NumPy QR/SVD over joint `mlp.shared_expert.{gate,up}_proj` with fallback `mlp.{gate,up}_proj`; writes `spectral_sig.npz` with `layers`, `basis_fp16`, `spec_fp16`, `frob_energy` | Replace MLX loader with torch unpack; NumPy math is portable unchanged; keep `ANCHOR_LAYERS_QWEN4 = (27, 31, 33, 35)` behavior and `<2` fallback |
| `compute_pairwise_overlap_matrix` | NumPy cosine overlap of `basis_fp16` per anchor layer; default `0.5` when signature missing or shape mismatch; `G_ii = 1.0` | Reuse unchanged; ensure `spectral_sig.npz` is present beside each lobe directory |
| `orthogonal_gain_normalize` | `w_vp = w_norm / sqrt(w_norm^T G w_norm)`, L2 norm clamped to `max_norm=1.05`, returns `(weights, max_rho)` rounded to 4 decimals; returns input unchanged for `<=1` weight | Reuse unchanged on CPU |
| `gram_vp_normalize` | Backwards-compatible wrapper calling `orthogonal_gain_normalize(weights, lobes_dir)` and returning only weights; its own `max_norm` argument is not forwarded (audited behavior) | Reuse unchanged; do not assume the wrapper's `max_norm` has an effect |
| `merge_cartridges_knots_ties_fast` | NumPy core math in `R×R` space; reads `loaded_items` tuples `(bid, alpha, tensors, cfg)`; skips 3D `LoRASwitchLinear` projections; norm-balances by median Frobenius norm; TSV-M soft whitening; SVD truncated to `r_cap=36`; returns `(merged_weights, r_cap)` with `mx.bfloat16` arrays; divides `B_out` by `base_scale` | Port output arrays to `torch.bfloat16`/`torch.float16`; keep exact `proj_prefixes` extraction from first tensors `.lora_a`, norm balancing, whitening, SVD, padding to `r_cap`, and `base_scale` division; caller must set adapter scale to `base_scale` |
| `LivingBrain.ensure_loaded` | Loads MLX model once under `RLock`; records `_load_time_s` | Load HF model once under a lock; record `load_time_s` |
| `LivingBrain.status` | Reports `model_id`, `loaded`, `load_time_s`, `active_signature`, `active_lobes`, `active_mem_mb`, `peak_mem_mb` | Same keys; use `cuda_memory_snapshot()` for memory fields |
| `LivingBrain.reset_to_base` | Strips MLX adapter wrappers and clears MLX cache | `strip_torch_adapter_layers`, `model.eval()`, `torch.cuda.empty_cache()` |
| `strip_adapter_layers` | Replaces `LoRALinear`/`DoRALinear`/`LoRASwitchLinear` with `.linear`; `LoRAEmbedding`/`DoRAEmbedding` with `.embedding` via `tree_unflatten` | Replace `MlxCompatLoraLinear` (and PEFT LoRA modules if loaded) with base layers; preserve parent module path |
| `LivingBrain.activate_lobes` | Filters `w > 0.01` + sealed adapter; optional Gram-VP normalize; signature cache; strips prior adapters; single `1.0` fast path; multi-lobe rank concat; `K >= 5` or `total_rank > 64` uses TSV-M `r_cap=36`; returns `active_lobes`, `swap_ms`, `cache_hit`, optional `mixed_rank`, `max_rho`, `composition` | Mirror exact branch conditions, weight scaling, return keys, and timing with `time.perf_counter()` |
| `LivingBrain.generate_text` | Formats chat prompt, selects sampler (`temp`, `top_p=0.9`), repetition penalty `1.12` over context `32`, optional thinking token cap, strips `<think>`, returns `text`, `elapsed_s`, `tokens`, `tok_per_s`, `swap_info`, `xray` | Reuse prompt formatting/tokenization semantics; preserve response fields for gateway compatibility |
| `LivingBrain.generate_hybrid` | Single-lobe fast path; spectral/domain dispatcher; Fast Path A simultaneous L2-VP rank stack when `factual_count == 0`, `total_rank <= 48`, `max_rho < 0.35`, `len <= 3`; Path B DAG phases; synthesis call with optional critic | Preserve dispatch conditions and phase log schema (`phase`, `phase_id`, `lobe_id`, `title`, `weights`, `depends_on`, `max_rho`, `swap_ms`, `elapsed_s`, `tokens`, `brief_preview`) |
| `LivingBrain.generate_multiphase` | Delegates to `generate_hybrid` | Delegate to CUDA `generate_hybrid` equivalent |
| `LivingBrain.inspect_lobe_weights` | Computes `energy = scale * ||A||_F * ||B||_F` per layer/module from `load_cartridge_tensors(adapter_dir, dtype=mx.float32)`; returns `book_id`, `fine_tune_type`, `rank`, `scale`, `adapted_layers_count`, `target_keys`, `adapter_params`, `adapter_size_mb`, `module_energy`, `layers` | Use torch unpack to float32; same norm product and JSON schema |
| `LivingBrain.active_architecture_xray` | Counts `LoRALinear`/`DoRALinear`/`LoRASwitchLinear`; classifies layers using `layer.is_linear` or `layer.layer_type == "linear_attention"`; returns `base_model`, `total_layers`, `active_lobes`, `adapted_layer_count`, `mlp_adapters_firing`, `full_attn_adapters_firing`, `gated_deltanet_ssm_layers_frozen`, `active_gpu_mem_mb`, `adapted_layers_sample` | Count custom/PEFT LoRA modules; preserve field names and classify linear-attention layers using target HF config/model attributes |
| `LivingBrain.fuse_lobe_permanently` | Requires `adapters/adapters.safetensors` specifically, then runs `python -m mlx_lm fuse --model <model_id> --adapter-path <adapter_dir> --save-path <out_dir>` | CUDA equivalent: dequantize to PEFT adapter and merge with PEFT `merge_and_unload` into a copy; note INT8-only lobes have no `adapters.safetensors` until converted, matching the audited guard |
| `OneModelGPULease` | `fcntl.flock` exclusive lock, JSON state, timeout, callbacks, Metal flush on release | Subclass `CudaOneModelLease` overriding `flush_metal_gpu`; keep lock/state path and JSON schema |

---

## 6. Wave 2 Acceptance Tests for the CUDA/PEFT Prototype

Run these on CPU first, then on GPU under `CudaOneModelLease`. Do not start CUDA work in Wave 1.

1. **INT8 unpack exactness (CPU):** For `coding_python_algorithms`, `critic_stem_steps`, `the_chronicles_of_aethelgard`, unpack with `unpack_mlx_cartridge` and a NumPy reference; assert identical shapes, key sets, and zero difference in the reconstructed values in BF16/FP16.
2. **Round-trip pack exactness (CPU):** Unpack an existing INT8 lobe, repack with `save_cartridge_int8_torch`, and compare every `.__q` and `.__s` tensor byte-for-byte against `adapters.int8.safetensors`.
3. **PEFT conversion coverage (CPU):** Convert all 43 lobes in `data_qwen4/lobes`; assert `len(peft_state) == len(mlx_a_bases) * 2`, rank shapes match config, scale metadata equals source config, and no `.__q`/`.__s` keys leak into `adapter_model.safetensors`.
4. **PEFT module binding (CPU/GPU):** Load the converted adapter into a frozen HF base; assert the set of PEFT LoRA parameter names equals the converted key set and that every target module was replaced; run one forward call with `lora_alpha=r` and confirm the LoRA delta matches `scale * (x @ A) @ B` within dtype tolerance.
5. **Numeric parity (GPU or CPU):** On fixed prompts, compare MLX `LivingBrain.generate_text` with `lobe_weights={bid: 1.0}` against the PyTorch/PEFT single-adapter path; record exact token match and logit differences. On CUDA BF16, target relative logit difference below `2e-2` and exact token match at greedy temperature `0.0` on a smoke prompt set.
6. **Hot-swap and cache behavior (GPU):** Verify base-only (`{}`) strips all adapters and returns `cache_hit: True`; repeated identical activation returns `cache_hit: True`; switching between `r=4`, `r=16`, and `r=24` lobes works without stale modules; measure `swap_ms`.
7. **Rank stack (GPU):** Activate 2–3 low-overlap skill lobes simultaneously; compare against sequential single-lobe reference and against MLX exact rank-stack output; assert the identity in Section 3.3 holds to dtype tolerance.
8. **VRAM budget evidence (GPU):** Run `cuda_memory_snapshot()` after load, after adapter activation, after generation, and after unload on 12 GB and/or 24 GB; record values in `results/`; assert peak stays below the planning budget with at least `1 GB` free.
9. **vLLM parity (GPU):** On the pinned vLLM version, load one converted PEFT lobe, generate with `max_loras=1`, and compare against the PEFT PyTorch path; verify all target modules are recognized and record `swap_ms` and memory.
10. **No-regression gate:** Keep the existing MLX code path untouched; CUDA code must not import or mutate `~/.dsh`, `data_factory/frontier_logs`, or production servers.
