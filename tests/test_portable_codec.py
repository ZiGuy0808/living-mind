"""CPU-only tests for Track W204 portable INT8 codec + MLX<->PEFT mapper (0.0 GB GPU)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file as load_numpy_file

from living_mind import portable_codec as pc


def _find_lobes_dir() -> Path | None:
    env_data = os.environ.get("LIVING_MIND_DATA")
    candidates: list[Path] = []
    if env_data:
        env_path = Path(env_data)
        candidates.extend([env_path / "lobes", env_path])
    repo = Path(__file__).resolve().parent.parent
    candidates.extend([repo / "data_qwen4" / "lobes", repo / "data" / "lobes"])
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _synthetic_mlx_state() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(204)
    return {
        "model.layers.24.self_attn.q_proj.lora_a": rng.normal(0, 0.2, size=(8, 4)).astype(np.float32),
        "model.layers.24.self_attn.q_proj.lora_b": rng.normal(0, 0.2, size=(4, 12)).astype(np.float32),
        "model.layers.24.mlp.shared_expert.down_proj.lora_a": rng.normal(0, 0.2, size=(6, 4)).astype(np.float32),
        "model.layers.24.mlp.shared_expert.down_proj.lora_b": rng.normal(0, 0.2, size=(4, 10)).astype(np.float32),
    }


# ─── Pack / Unpack ───────────────────────────────────────────────────────────


def test_pack_int8_tensors_matches_reference_algorithm_exactly():
    rng = np.random.default_rng(7)
    tensors = {
        "model.layers.0.self_attn.q_proj.lora_a": rng.normal(0, 0.5, size=(16, 8)).astype(np.float32),
        "model.layers.0.self_attn.q_proj.lora_b": rng.normal(0, 0.5, size=(8, 24)).astype(np.float32),
        "zero_row": np.vstack([np.zeros((1, 8), dtype=np.float32), rng.normal(0, 0.1, (7, 8)).astype(np.float32)]),
        "small_2d": rng.normal(0, 0.2, size=(2, 3)).astype(np.float32),  # <64 elements -> fp16 fallback
        "small_1d": rng.normal(0, 0.2, size=(9,)).astype(np.float32),  # <2D -> fp16 fallback
    }
    packed = pc.pack_int8_tensors(tensors)

    for name in (
        "model.layers.0.self_attn.q_proj.lora_a",
        "model.layers.0.self_attn.q_proj.lora_b",
        "zero_row",
    ):
        arr = tensors[name]
        max_abs = np.max(np.abs(arr), axis=-1, keepdims=True)
        exp_scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float16)
        exp_q = np.clip(np.rint(arr / exp_scale.astype(np.float32)), -127, 127).astype(np.int8)
        assert packed[f"{name}.__q"].dtype == np.int8
        assert packed[f"{name}.__s"].dtype == np.float16
        assert packed[f"{name}.__q"].shape == arr.shape
        assert packed[f"{name}.__s"].shape == arr.shape[:-1] + (1,)
        assert np.array_equal(packed[f"{name}.__q"], exp_q)
        assert np.array_equal(packed[f"{name}.__s"], exp_scale)
        assert not np.isnan(packed[f"{name}.__s"]).any()

    # Small / rank-1 tensors are stored directly as float16 without quant metadata.
    assert "small_2d" in packed and "small_2d.__q" not in packed
    assert "small_1d" in packed and "small_1d.__q" not in packed
    assert packed["small_2d"].dtype == np.float16
    assert packed["small_1d"].dtype == np.float16
    assert np.array_equal(packed["small_2d"], tensors["small_2d"].astype(np.float16))
    assert np.array_equal(packed["small_1d"], tensors["small_1d"].astype(np.float16))


def test_unpack_int8_tensors_float32_and_float16_exact():
    tensors = _synthetic_mlx_state()
    tensors["tiny"] = np.array([0.25, -0.5, 0.125], dtype=np.float32)
    packed = pc.pack_int8_tensors(tensors)

    unpacked32 = pc.unpack_int8_tensors(packed, dtype=np.float32)
    assert set(unpacked32.keys()) == set(tensors.keys())
    for k in tensors:
        if f"{k}.__q" in packed:
            exp = (packed[f"{k}.__q"].astype(np.float32) * packed[f"{k}.__s"].astype(np.float32))
            assert unpacked32[k].dtype == np.float32
            assert np.array_equal(unpacked32[k], exp)
        else:
            assert unpacked32[k].dtype == np.float32
            assert np.array_equal(unpacked32[k], packed[k].astype(np.float32))

    unpacked16 = pc.unpack_int8_tensors(packed, dtype=np.float16)
    for k in tensors:
        if f"{k}.__q" in packed:
            exp = (packed[f"{k}.__q"].astype(np.float16) * packed[f"{k}.__s"].astype(np.float16))
            assert unpacked16[k].dtype == np.float16
            assert np.array_equal(unpacked16[k], exp)
        else:
            assert unpacked16[k].dtype == np.float16
            assert np.array_equal(unpacked16[k], packed[k])


def test_unpack_missing_scale_and_bad_scale_shape_raise():
    packed = pc.pack_int8_tensors(
        {"a": np.ones((8, 8), dtype=np.float32) * 0.3}
    )
    bad_missing = {"a.__q": packed["a.__q"]}
    with pytest.raises(KeyError):
        pc.unpack_int8_tensors(bad_missing, dtype=np.float32)

    bad_shape = {
        "a.__q": packed["a.__q"],
        "a.__s": np.ones((8, 2), dtype=np.float16),
    }
    with pytest.raises(ValueError):
        pc.unpack_int8_tensors(bad_shape, dtype=np.float32)


def test_save_load_roundtrip_and_weight_path_preference(tmp_path):
    tensors = _synthetic_mlx_state()
    adapter_dir = tmp_path / "adapters"
    adapter_dir.mkdir()
    # Existing fp16 file should be removed unless keep_fp16=True.
    old_fp = adapter_dir / "adapters.safetensors"
    old_fp.write_bytes(b"old-fp16")
    info = pc.save_cartridge_int8(tensors, adapter_dir, keep_fp16=False)
    assert info["format"] == "int8_per_channel"
    assert Path(info["path"]).exists()
    assert not old_fp.exists()
    assert pc.adapter_weight_path(adapter_dir).name == "adapters.int8.safetensors"

    loaded = pc.load_cartridge_tensors(adapter_dir, dtype=np.float32)
    assert set(loaded.keys()) == set(tensors.keys())
    raw = load_numpy_file(str(adapter_dir / "adapters.int8.safetensors"))
    repacked = pc.pack_int8_tensors(loaded)
    for k, v in raw.items():
        assert np.array_equal(v, repacked[k])

    # keep_fp16=True preserves an existing fp16 file; weight path still prefers INT8.
    adapter_dir2 = tmp_path / "adapters2"
    adapter_dir2.mkdir()
    fp2 = adapter_dir2 / "adapters.safetensors"
    fp2.write_bytes(b"keep-me")
    pc.save_cartridge_int8(tensors, adapter_dir2, keep_fp16=True)
    assert fp2.exists()
    assert pc.adapter_weight_path(adapter_dir2).name == "adapters.int8.safetensors"


def test_load_missing_weights_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        pc.load_cartridge_tensors(tmp_path / "empty" / "adapters", dtype=np.float32)
    with pytest.raises(FileNotFoundError):
        pc.unpack_mlx_cartridge_numpy(tmp_path / "empty.safetensors", dtype=np.float32)


def test_real_int8_lobes_bit_exact_pack_unpack_parity():
    lobes_dir = _find_lobes_dir()
    if lobes_dir is None:
        pytest.skip("no data_qwen4/lobes directory present")
    int8_files = sorted(lobes_dir.glob("*/adapters/adapters.int8.safetensors"))
    if not int8_files:
        pytest.skip("no real .int8.safetensors lobes present")
    checked = 0
    for src in int8_files:
        raw = load_numpy_file(str(src))
        unpacked32 = pc.unpack_mlx_cartridge_numpy(src, dtype=np.float32)
        unpacked16 = pc.unpack_mlx_cartridge_numpy(src, dtype=np.float16)
        q_keys = [k for k in raw if k.endswith(".__q")]
        s_keys = [k for k in raw if k.endswith(".__s")]
        assert len(unpacked32) == len(q_keys) + sum(
            1 for k in raw if not k.endswith((".__q", ".__s"))
        )
        assert all(not k.endswith((".__q", ".__s")) for k in unpacked32)
        assert all(k[:-4] in unpacked32 for k in q_keys)
        # Exact dequant formula on sample tensors.
        for qk in q_keys[:2]:
            base = qk[:-4]
            sk = f"{base}.__s"
            assert tuple(raw[sk].shape) == tuple(raw[qk].shape[:-1]) + (1,)
            assert np.array_equal(
                unpacked32[base],
                raw[qk].astype(np.float32) * raw[sk].astype(np.float32),
            )
            assert np.array_equal(
                unpacked16[base],
                raw[qk].astype(np.float16) * raw[sk].astype(np.float16),
            )
        # Re-pack dequantized tensors -> byte-identical .__q and .__s arrays.
        repacked = pc.pack_int8_tensors(unpacked32)
        assert set(repacked.keys()) == set(raw.keys())
        for k, v in raw.items():
            assert np.array_equal(repacked[k], v), f"roundtrip mismatch for {src}::{k}"
        assert len(s_keys) == len(q_keys) or len(s_keys) >= len(q_keys)
        checked += 1
    assert checked >= 1


# ─── Key & Shape Mapping ─────────────────────────────────────────────────────


def test_mlx_peft_key_mapping_and_legacy_prefix():
    mlx_q_a = "model.layers.24.self_attn.q_proj.lora_a"
    mlx_q_b = "model.layers.24.self_attn.q_proj.lora_b"
    peft_q_a = "base_model.model.model.layers.24.self_attn.q_proj.lora_A.weight"
    peft_q_b = "base_model.model.model.layers.24.self_attn.q_proj.lora_B.weight"

    assert pc.mlx_key_to_peft_key(mlx_q_a) == peft_q_a
    assert pc.mlx_key_to_peft_key(mlx_q_b) == peft_q_b
    assert pc.peft_key_to_mlx_key(peft_q_a) == mlx_q_a
    assert pc.peft_key_to_mlx_key(peft_q_b) == mlx_q_b

    legacy = "language_model.model.layers.16.mlp.gate_proj.lora_a"
    assert pc.mlx_key_to_peft_key(legacy) == (
        "base_model.model.model.layers.16.mlp.gate_proj.lora_A.weight"
    )

    with pytest.raises(ValueError):
        pc.mlx_key_to_peft_key("model.layers.0.self_attn.q_proj.weight")
    with pytest.raises(ValueError):
        pc.peft_key_to_mlx_key("base_model.model.model.layers.0.self_attn.q_proj.weight")


def test_state_mapping_shapes_and_scale_roundtrip():
    rng = np.random.default_rng(11)
    a = rng.normal(0, 0.1, size=(10, 4)).astype(np.float32)
    b = rng.normal(0, 0.1, size=(4, 14)).astype(np.float32)
    mlx_state = {
        "model.layers.3.self_attn.q_proj.lora_a": a,
        "model.layers.3.self_attn.q_proj.lora_b": b,
    }

    peft = pc.mlx_lora_to_peft(mlx_state, scale=1.0, rank=4)
    pa = peft["base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight"]
    pb = peft["base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight"]
    assert pa.shape == (4, 10)
    assert pb.shape == (14, 4)
    assert np.array_equal(pa, a.T)
    assert np.array_equal(pb, b.T)

    back = pc.peft_lora_to_mlx(peft, scale=1.0, rank=4)
    assert set(back.keys()) == set(mlx_state.keys())
    assert np.array_equal(back["model.layers.3.self_attn.q_proj.lora_a"], a)
    assert np.array_equal(back["model.layers.3.self_attn.q_proj.lora_b"], b)

    # Fold non-integer scale into PEFT lora_B; inverse divides it back out.
    scale = 1.6
    peft_s = pc.mlx_lora_to_peft(mlx_state, scale=scale, rank=4)
    pb_s = peft_s["base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight"]
    np.testing.assert_allclose(pb_s, b.T * np.float32(scale), rtol=1e-6, atol=1e-7)
    back_s = pc.peft_lora_to_mlx(peft_s, scale=scale, rank=4)
    np.testing.assert_allclose(back_s["model.layers.3.self_attn.q_proj.lora_b"], b, rtol=1e-5, atol=1e-6)

    with pytest.raises(KeyError):
        pc.mlx_lora_to_peft({"model.layers.3.self_attn.q_proj.lora_a": a})
    with pytest.raises(ValueError):
        pc.mlx_lora_to_peft(mlx_state, rank=8)
    with pytest.raises(ValueError):
        pc.peft_lora_to_mlx(peft, scale=0.0)


def test_lobe_conversion_to_peft_and_back(tmp_path):
    lobe_dir = tmp_path / "dune_lobe"
    adapter_dir = lobe_dir / "adapters"
    adapter_dir.mkdir(parents=True)
    mlx_state = {k: (v * 0.5).astype(np.float32) for k, v in _synthetic_mlx_state().items()}
    pc.save_cartridge_int8(mlx_state, adapter_dir)
    cfg = {
        "book_id": "dune_lobe",
        "fine_tune_type": "lora",
        "is_moe": True,
        "num_layers": 2,
        "lora_parameters": {
            "rank": 4,
            "scale": 1.6,
            "dropout": 0.05,
            "keys": ["self_attn.q_proj", "mlp.shared_expert.down_proj"],
        },
        "model": "neutral-base-model",
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    peft_dir = tmp_path / "dune_peft"
    info = pc.convert_mlx_lobe_to_peft(
        lobe_dir,
        peft_dir,
        base_model_name_or_path="neutral/base-model",
        base_num_layers=40,
    )
    assert info["rank"] == 4
    assert info["scale"] == pytest.approx(1.6)
    assert info["tensors"] == 4
    peft_state = load_numpy_file(str(peft_dir / "adapter_model.safetensors"))
    assert "base_model.model.model.layers.24.self_attn.q_proj.lora_A.weight" in peft_state
    assert "base_model.model.model.layers.24.self_attn.q_proj.lora_B.weight" in peft_state
    assert peft_state[
        "base_model.model.model.layers.24.self_attn.q_proj.lora_A.weight"
    ].shape == (4, 8)
    assert peft_state[
        "base_model.model.model.layers.24.self_attn.q_proj.lora_B.weight"
    ].shape == (12, 4)
    peft_cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert peft_cfg["peft_type"] == "LORA"
    assert peft_cfg["r"] == 4
    assert peft_cfg["lora_alpha"] == 4
    assert peft_cfg["source_scale"] == pytest.approx(1.6)
    assert peft_cfg["layers_to_transform"] == [38, 39]
    assert peft_cfg["base_model_name_or_path"] == "neutral/base-model"

    back_dir = tmp_path / "dune_back"
    back_info = pc.convert_peft_to_mlx_lobe(peft_dir, back_dir)
    assert back_info["rank"] == 4
    assert back_info["scale"] == pytest.approx(1.6)
    back_state = pc.load_cartridge_tensors(back_dir / "adapters", dtype=np.float32)
    assert set(back_state.keys()) == set(mlx_state.keys())
    for key, original in mlx_state.items():
        np.testing.assert_allclose(back_state[key], original, rtol=0.08, atol=0.02)


def test_optional_torch_helpers_roundtrip_when_torch_installed(tmp_path):
    if not pc.torch_available():
        pytest.skip("torch is not installed in this environment")
    import torch
    from safetensors.torch import load_file as load_torch_file

    tensors = _synthetic_mlx_state()
    adapter_dir = tmp_path / "torch_adapters"
    info = pc.save_cartridge_int8_torch(tensors, adapter_dir)
    assert info["format"] == "int8_per_channel"
    raw = load_torch_file(str(adapter_dir / "adapters.int8.safetensors"))
    torch_unpacked = pc.load_cartridge_tensors_torch(
        adapter_dir, dtype=torch.float32, device="cpu"
    )
    np_unpacked = pc.load_cartridge_tensors(adapter_dir, dtype=np.float32)
    assert set(torch_unpacked.keys()) == set(np_unpacked.keys())
    for key in np_unpacked:
        assert torch_unpacked[key].shape == np_unpacked[key].shape
        assert np.allclose(torch_unpacked[key].cpu().numpy(), np_unpacked[key])
    assert all(k.endswith((".__q", ".__s")) or k in tensors for k in raw)
