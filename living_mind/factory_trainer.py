from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .academic_arena import (
    ACADEMIC_MATH_SYS,
    ACADEMIC_MCQ_SYS,
    extract_boxed,
    extract_mcq_letter,
    format_mcq_prompt,
    grade_math_answer,
)
from .cartridge_codec import (
    adapter_size_mb,
    extract_spectral_signature,
    save_cartridge_int8,
)
from .config import DATA_DIR, LOBES_DIR, StudyConfig
from .gpu_lease import OneModelGPULease
from .vault import ExactVault

CATALOG_PATH = DATA_DIR / "catalog.json"


def _ngrams_13(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(toks) < 13:
        return {" ".join(toks)} if len(toks) >= 6 else set()
    return {" ".join(toks[i : i + 13]) for i in range(len(toks) - 12)}


def build_eval_ngram_index(eval_texts: list[str]) -> set[str]:
    idx: set[str] = set()
    for t in eval_texts:
        idx.update(_ngrams_13(t))
    return idx


def is_contaminated(text: str, eval_ngrams: set[str]) -> bool:
    if not eval_ngrams:
        return False
    return bool(_ngrams_13(text) & eval_ngrams)


def update_catalog_entry(entry: dict[str, Any]) -> None:
    """Persist clean, organized cartridge metadata into `data_qwen4/catalog.json`."""
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cat: dict[str, Any] = {"version": "v4", "updated_at": time.time(), "cartridges": {}}
    if CATALOG_PATH.exists():
        try:
            cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    cat.setdefault("cartridges", {})[entry["lobe_id"]] = {
        **entry,
        "sealed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    cat["updated_at"] = time.time()
    CATALOG_PATH.write_text(json.dumps(cat, indent=2), encoding="utf-8")


def run_pytest_on_solution(solution_code: str, test_code: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    """Run real isolated `pytest` verification on a Python solution + unit test suite."""
    if not solution_code.strip() or not test_code.strip():
        return False, "empty_code"
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        (td_p / "solution.py").write_text(solution_code, encoding="utf-8")
        # Support both `from solution import *` and inline test references cleanly
        wrapped_test = "from solution import *\n\n" + test_code
        (td_p / "test_solution.py").write_text(wrapped_test, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", str(td_p / "test_solution.py")],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            return proc.returncode == 0, out[-500:]
        except subprocess.TimeoutExpired:
            return False, "TimeoutError: pytest exceeded 5s"
        except Exception as e:
            return False, str(e)[:300]


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the longest non-empty code block (usually the full solution)
        valid = [b.strip() for b in blocks if b.strip()]
        if valid:
            return max(valid, key=len)
    # Fallback: strip <think> and look for `def ` or `class `
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    idx = clean.find("def ")
    if idx != -1:
        return clean[idx:].strip()
    return clean


def train_int8_cartridge(
    brain: Any,
    vault: ExactVault,
    *,
    lobe_id: str,
    display_name: str,
    domain: str,
    subdomain: str,
    sys_prompt: str,
    sft_pairs: list[tuple[str, str]],
    orpo_pairs: list[tuple[str, str, Optional[str]]] | None = None,
    vault_reference_text: str = "",
    rank: int = 16,
    scale: float = 2.0,
    iters: int = 96,
    max_seq_length: int = 1400,
    learning_rate: Optional[float] = None,
    lora_plus_lambda: float = 1.0,
    pack_sequences: bool = False,
    training_method: str = "v4_stream_clean_orpo_int8",
) -> dict[str, Any]:
    """
    V4 Cartridge Trainer:
      - Sequence Packing (packs 2 short SFT pairs into one Metal step -> ~1.8x faster training!)
      - Hard-Mined On-Policy ORPO (drills only missed mistakes with anti-overthinking concise targets!)
      - Supports Rank-16 SFT (~3.4 MB INT8!) AND Rank-4 Critics (~0.9 MB INT8!)
      - Auto-seals per-channel INT8 weights + extracts Arrow–LoGo Spectral Signature (`spectral_sig.npz`)!
    """
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import save_config

    from .brain import enable_training_grad_checkpoint, strip_adapter_layers
    from .shadow_forge import _split_pass_orpo_step, _tokenize_keep_prompt
    from .study_engine import GENERAL_REPLAY_ANCHORS, _detect_is_moe

    adapter_dir = LOBES_DIR / lobe_id / "adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    lease = OneModelGPULease()
    t_start = time.perf_counter()
    with lease.acquire(f"train_{lobe_id}", brain.model_id):
        with brain._lock:
            model, tokenizer = brain.ensure_loaded()
            strip_adapter_layers(model)
            is_moe = _detect_is_moe(model)
            lr = learning_rate if learning_rate is not None else (1.3e-4 if rank <= 8 else (1.1e-4 if is_moe else 7.5e-5))
            cfg = StudyConfig(rank=rank, scale=scale, learning_rate=lr, max_seq_length=max_seq_length)
            num_layers = min(16, len(model.layers))
            lora_params = {"rank": cfg.rank, "scale": cfg.scale, "dropout": 0.05, "keys": cfg.resolved_keys(is_moe=is_moe)}
            model.freeze()
            linear_to_lora_layers(model, num_layers, lora_params, use_dora=False)
            enable_training_grad_checkpoint(model)
            save_config(
                {
                    "fine_tune_type": "lora",
                    "num_layers": num_layers,
                    "lora_parameters": lora_params,
                    "model": brain.model_id,
                    "book_id": lobe_id,
                    "display_name": display_name,
                    "domain": domain,
                    "subdomain": subdomain,
                    "is_moe": is_moe,
                    "training_method": training_method,
                    "weight_format": "int8_per_channel",
                },
                adapter_dir / "adapter_config.json",
            )

            # Tokenize SFT items (strictly EOS-safe: drop truncated mid-thought examples!)
            sft_toks: list[tuple[list[int], int]] = []
            trunc_count = 0
            for q, a in sft_pairs:
                tok_out = _tokenize_keep_prompt(tokenizer, sys_prompt, q, a, max_seq_length, return_truncated=True)
                c_ids, c_off, was_trunc = tok_out
                if was_trunc:
                    trunc_count += 1
                if len(c_ids) < max_seq_length - 4 and len(c_ids) > c_off + 4:
                    sft_toks.append((c_ids, c_off))
            if trunc_count:
                print(f"  [LM-TRAIN-TRUNC] {lobe_id}: dropped/truncated {trunc_count}/{len(sft_pairs)} SFT examples at max_seq_length={max_seq_length}", flush=True)

            if pack_sequences:
                print(
                    f"  [LM-TRAIN-GUARD] pack_sequences=True requested for {lobe_id} but chat-SFT packing is unsafe "
                    "(sample B prompt tokens would be supervised without per-token loss masks). Forcing pack_sequences=False.",
                    flush=True,
                )
                pack_sequences = False

            dataset: list[dict[str, Any]] = []
            # Sequence Packing is intentionally disabled for chat SFT: packed samples have different prompt
            # boundaries and would leak prompt tokens into the supervised loss without per-token masks.
            if pack_sequences and len(sft_toks) >= 2:
                raise RuntimeError("Unsafe chat-SFT packing is disabled: provide per-token loss masks before enabling.")
            for ids, off in sft_toks:
                dataset.append({"chosen_ids": mx.array([ids], dtype=mx.int32), "chosen_off": off, "rejected_ids": None, "rejected_off": 0})

            # Add Hard-Mined On-Policy ORPO pairs (2x weight so mistakes get drilled deeply!)
            orpo_cnt = 0
            orpo_trunc_count = 0
            for q, ch, rej in (orpo_pairs or []):
                c_ids, c_off, c_trunc = _tokenize_keep_prompt(tokenizer, sys_prompt, q, ch, max_seq_length, return_truncated=True)
                if c_trunc:
                    orpo_trunc_count += 1
                if len(c_ids) >= max_seq_length - 4:
                    continue
                r_ids_arr, r_off = None, 0
                if rej and rej.strip():
                    r_ids, r_off, r_trunc = _tokenize_keep_prompt(tokenizer, sys_prompt, q, rej, min(900, max_seq_length), return_truncated=True)
                    if r_trunc:
                        orpo_trunc_count += 1
                    if len(r_ids) > r_off + 4:
                        r_ids_arr = mx.array([r_ids], dtype=mx.int32)
                for _ in range(2):
                    dataset.append({"chosen_ids": mx.array([c_ids], dtype=mx.int32), "chosen_off": c_off, "rejected_ids": r_ids_arr, "rejected_off": r_off})
                orpo_cnt += 1
            if orpo_trunc_count:
                print(f"  [LM-TRAIN-TRUNC] {lobe_id}: truncated {orpo_trunc_count} ORPO answer(s) at max_seq_length budget", flush=True)

            # Replay anchors so base fluency never degrades
            for q, a in random.Random(hash(lobe_id) & 0xFFFF).sample(GENERAL_REPLAY_ANCHORS, k=6):
                c_ids, c_off = _tokenize_keep_prompt(tokenizer, "Answer concisely and accurately.", q, a, 512)
                dataset.append({"chosen_ids": mx.array([c_ids], dtype=mx.int32), "chosen_off": c_off, "rejected_ids": None, "rejected_off": 0})

            if not dataset:
                raise RuntimeError(f"Empty training dataset for {lobe_id}")

            rng = random.Random(1337 + len(lobe_id))
            rng.shuffle(dataset)
            print(
                f"  [{lobe_id}] Training r={rank} INT8 cartridge | steps={iters} | items={len(dataset)} "
                f"(sft_raw={len(sft_toks)}, orpo_hard={orpo_cnt}, packed={pack_sequences})",
                flush=True,
            )

            import mlx.core as mx
            import mlx.optimizers as optim
            from mlx.utils import tree_flatten, tree_unflatten

            warm_n = min(6, max(1, iters // 10))
            lr_a = cfg.learning_rate
            lr_b = lr_a * max(1.0, float(lora_plus_lambda))
            sched_a = optim.schedulers.join_schedules(
                [optim.schedulers.linear_schedule(lr_a * 0.1, lr_a, warm_n), optim.schedulers.cosine_decay(lr_a, max(1, iters - warm_n), lr_a * 0.12)],
                [warm_n],
            )
            sched_b = optim.schedulers.join_schedules(
                [optim.schedulers.linear_schedule(lr_b * 0.1, lr_b, warm_n), optim.schedulers.cosine_decay(lr_b, max(1, iters - warm_n), lr_b * 0.12)],
                [warm_n],
            )
            optimizer_a = optim.AdamW(learning_rate=sched_a, weight_decay=0.02)
            optimizer_b = optim.AdamW(learning_rate=sched_b, weight_decay=0.02)

            model.train()
            losses: list[float] = []
            t_rep = time.perf_counter()
            toks = 0
            for step in range(1, iters + 1):
                ex = dataset[(step - 1) % len(dataset)]
                lv, g = _split_pass_orpo_step(model, ex, lambda_or=0.09, label_smoothing=0.03, num_trainable_layers=num_layers)
                g, _ = optim.clip_grad_norm(g, max_norm=1.0)
                if lora_plus_lambda > 1.01:
                    flat_g = tree_flatten(g)
                    ga = tree_unflatten([(k, v) for k, v in flat_g if not k.endswith(".lora_b") and k != "lora_b"])
                    gb = tree_unflatten([(k, v) for k, v in flat_g if k.endswith(".lora_b") or k == "lora_b"])
                    if ga:
                        optimizer_a.update(model, ga)
                    if gb:
                        optimizer_b.update(model, gb)
                    mx.eval(model.trainable_parameters(), optimizer_a.state, optimizer_b.state)
                else:
                    optimizer_a.update(model, g)
                    mx.eval(model.trainable_parameters(), optimizer_a.state)
                mx.clear_cache()
                time.sleep(0.015)
                losses.append(lv)
                toks += int(ex["chosen_ids"].shape[1])
                if step % 20 == 0 or step == iters:
                    dt = max(time.perf_counter() - t_rep, 1e-4)
                    avg_l = sum(losses[-10:]) / min(10, len(losses))
                    print(f"  [{lobe_id}] step {step:3d}/{iters} | loss={avg_l:.4f} | {toks/dt:.1f} tok/s", flush=True)
                    t_rep = time.perf_counter()
                    toks = 0

            # Seal as Per-Channel INT8 (~3.4 MB for r=16, ~0.9 MB for r=4!)
            flat_params = dict(tree_flatten(model.trainable_parameters()))
            pack_info = save_cartridge_int8(flat_params, adapter_dir, keep_fp16=False)
            model.eval()
            strip_adapter_layers(model)
            mx.clear_cache()
            brain._active_signature = "base"
            brain._active_lobes = {}

    # Extract Arrow–LoGo Spectral Signature (<15 ms CPU) for 500-cartridge routing & Gram-VP scaling
    extract_spectral_signature(adapter_dir)

    # Index clean routing metadata + optional compressed Zstd Vault reference
    routing_summary = (
        f"{display_name}\nDomain: {domain} / {subdomain}\n"
        + "\n".join(q[:180] for q, _ in sft_pairs[:25])
    )
    if vault_reference_text.strip():
        routing_summary = routing_summary + "\n\n" + vault_reference_text.strip()
    vault.ingest_book(
        title=display_name,
        raw_text=routing_summary,
        source_name=f"{lobe_id}.md",
        book_id=lobe_id,
    )
    vault.set_book_domain(lobe_id, domain)
    vault.update_lobe_status(
        lobe_id,
        status="sealed",
        mastery_pre=None,
        mastery_post=None,
        meta={
            "adapter_size_mb": pack_info["size_mb"],
            "rank": rank,
            "format": "int8_per_channel",
            "hard_mined_orpo": orpo_cnt,
            "dataset_size": len(dataset),
            "subdomain": subdomain,
            "mastery_measured": False,
        },
    )
    elapsed_s = round(time.perf_counter() - t_start, 1)
    print(
        f"  SEALED INT8 '{lobe_id}' ({pack_info['size_mb']} MB, r={rank} | loss {losses[0]:.2f} -> {losses[-1]:.2f} | {elapsed_s}s)",
        flush=True,
    )
    return {
        "lobe_id": lobe_id,
        "display_name": display_name,
        "domain": domain,
        "subdomain": subdomain,
        "size_mb": pack_info["size_mb"],
        "rank": rank,
        "format": "int8_per_channel",
        "dataset_size": len(dataset),
        "hard_mined_orpo": orpo_cnt,
        "start_loss": round(losses[0], 4),
        "end_loss": round(losses[-1], 4),
        "train_elapsed_s": elapsed_s,
    }
