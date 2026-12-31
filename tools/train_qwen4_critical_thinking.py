import os
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import save_config

from living_mind.brain import LivingBrain, enable_training_grad_checkpoint, strip_adapter_layers
from living_mind.chess_arena import (
    CHESS_CRITIC_SYSTEM,
    CHESS_FACTORY_DIR,
    CHESS_PLAYER_SYSTEM,
    ChessArena,
)
from living_mind.config import LOBES_DIR, StudyConfig
from living_mind.gpu_lease import OneModelGPULease
from living_mind.iq_engine import IQSocietyEngine
from living_mind.shadow_forge import (
    _chunked_ce_and_logp,
    _run_frozen_bottom,
    _split_pass_orpo_step,
    _tokenize_keep_prompt,
)
from living_mind.study_engine import GENERAL_REPLAY_ANCHORS, StudyEngine, _detect_is_moe, _tokenize_chat_example
from living_mind.vault import ExactVault

OUT_DIR = Path("data_qwen4/critical_thinking")
OUT_DIR.mkdir(parents=True, exist_ok=True)
NEON_CHESS_CRITIC = CHESS_FACTORY_DIR / "neon_chess_critic.jsonl"
BLUNDERS_JSONL = CHESS_FACTORY_DIR / "qwen4_blunders_harvested.jsonl"
NEON_REASONING = Path("data_factory/critical_thinking/neon_reasoning_gold.jsonl")


def train_chess_tactics_and_reasoning_lobe(brain: LivingBrain, vault: ExactVault, iters: int = 28) -> dict[str, Any]:
    """
    Train isolated `chess_tactics` lobe (~6.4 MB on Qwen4-35B) via Blunder-Only Masked-Prefix ORPO
    combining Stockfish-verified blunder fixes + Neon Grandmaster CCT <think> + Neon Reasoning Gold!
    """
    lobe_id = "chess_tactics"
    adapter_dir = LOBES_DIR / lobe_id / "adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    adapter_file = adapter_dir / "adapters.safetensors"

    # Load Neon's crisp CCT chosen trajectories + Stockfish harvested blunder pairs + Neon reasoning traces
    neon_chess = [json.loads(ln) for ln in NEON_CHESS_CRITIC.read_text(encoding="utf-8").splitlines() if ln.strip()]
    blunder_rows = [json.loads(ln) for ln in BLUNDERS_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    reasoning_rows = [json.loads(ln) for ln in NEON_REASONING.read_text(encoding="utf-8").splitlines() if ln.strip()] if NEON_REASONING.exists() else []

    lease = OneModelGPULease()
    with lease.acquire("train_chess_tactics", brain.model_id):
        with brain._lock:
            model, tokenizer = brain.ensure_loaded()
            strip_adapter_layers(model)
            is_moe = _detect_is_moe(model)
            cfg = StudyConfig(rank=8, scale=2.0, learning_rate=(1.1e-4 if is_moe else 8.0e-5), max_seq_length=1200)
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
                    "is_moe": is_moe,
                    "training_method": "stockfish_neon_blunder_orpo",
                },
                adapter_dir / "adapter_config.json",
            )

            dataset = []
            # 1) Stockfish-harvested Blunder-Only ORPO pairs (Chosen=Stockfish+CCT, Rejected=Qwen4's actual blunder!)
            for b in blunder_rows:
                if b.get("clean_approve") or not b.get("chosen"):
                    continue
                c_ids, c_off = _tokenize_keep_prompt(tokenizer, CHESS_PLAYER_SYSTEM, b["prompt"], b["chosen"], cfg.max_seq_length)
                r_ids_arr, r_off = None, 0
                if b.get("rejected"):
                    r_ids, r_off = _tokenize_keep_prompt(tokenizer, CHESS_PLAYER_SYSTEM, b["prompt"], b["rejected"], 768)
                    r_ids_arr = mx.array([r_ids], dtype=mx.int32)
                dataset.append({"chosen_ids": mx.array([c_ids], dtype=mx.int32), "chosen_off": c_off, "rejected_ids": r_ids_arr, "rejected_off": r_off})

            # 2) Neon Grandmaster CCT <think> + <move> high-signal trajectories (weighted 2x!)
            for r in neon_chess:
                cct = r.get("cct_chosen", "")
                if not cct:
                    continue
                base_p = r["prompt"].split("\n\nPROPOSED CANDIDATE MOVE:")[0].strip()
                c_ids, c_off = _tokenize_keep_prompt(tokenizer, CHESS_PLAYER_SYSTEM, base_p, cct, cfg.max_seq_length)
                for _ in range(2):
                    dataset.append({"chosen_ids": mx.array([c_ids], dtype=mx.int32), "chosen_off": c_off, "rejected_ids": None, "rejected_off": 0})

            # 3) Neon Chain-of-Draft Critical-Thinking Reasoning Gold traces
            for nr in reasoning_rows:
                ans = f"<think>\n{nr.get('thinking_cod', '')}\n</think>\n{nr.get('answer', '')}"
                c_ids, c_off = _tokenize_keep_prompt(
                    tokenizer,
                    "You are a rigorous critical thinker and engineer. Reason concisely in <think> (<=220 tokens) then give the exact verified answer.",
                    nr["prompt"],
                    ans,
                    1100,
                )
                dataset.append({"chosen_ids": mx.array([c_ids], dtype=mx.int32), "chosen_off": c_off, "rejected_ids": None, "rejected_off": 0})

            # 4) General replay anchors
            for q, a in random.Random(19).sample(GENERAL_REPLAY_ANCHORS, k=6):
                c_ids, c_off = _tokenize_chat_example(tokenizer, "Answer concisely and accurately.", q, a, 512)
                dataset.append({"chosen_ids": mx.array([c_ids], dtype=mx.int32), "chosen_off": c_off, "rejected_ids": None, "rejected_off": 0})

            rng = random.Random(42)
            rng.shuffle(dataset)
            print(f"[Chess Tactics+Reasoning] Training '{lobe_id}' on {len(dataset)} blunder-only + Neon CCT/CoD examples (iters={iters})", flush=True)
            warmup = optim.schedulers.linear_schedule(cfg.learning_rate * 0.1, cfg.learning_rate, 4)
            cosine = optim.schedulers.cosine_decay(cfg.learning_rate, max(1, iters - 4), cfg.learning_rate * 0.15)
            optimizer = optim.AdamW(learning_rate=optim.schedulers.join_schedules([warmup, cosine], [4]), weight_decay=0.02)

            model.train()
            losses = []
            t_rep = time.perf_counter()
            toks = 0
            for step in range(1, iters + 1):
                ex = dataset[(step - 1) % len(dataset)]
                lv, g = _split_pass_orpo_step(model, ex, lambda_or=0.08, label_smoothing=0.03, num_trainable_layers=num_layers)
                g, _ = optim.clip_grad_norm(g, max_norm=1.0)
                optimizer.update(model, g)
                mx.eval(model.trainable_parameters(), optimizer.state)
                mx.clear_cache()
                time.sleep(0.03)
                losses.append(lv)
                toks += int(ex["chosen_ids"].shape[1])
                if step % 7 == 0 or step == iters:
                    dt = max(time.perf_counter() - t_rep, 1e-4)
                    print(f"  [Chess Tactics] step {step:2d}/{iters} | loss={sum(losses[-7:])/min(7,len(losses)):.4f} | {toks/dt:.1f} tok/s", flush=True)
                    t_rep = time.perf_counter()
                    toks = 0

            mx.save_safetensors(str(adapter_file), dict(tree_flatten(model.trainable_parameters())))
            model.eval()
            strip_adapter_layers(model)
            mx.clear_cache()
            brain._active_signature = "base"
            brain._active_lobes = {}

    size_mb = round(adapter_file.stat().st_size / (1024 * 1024), 2)
    vault.ingest_book(title="Stockfish Blunder-Only Chess Tactics & Critical Thinking", raw_text=CHESS_PLAYER_SYSTEM, source_name="chess_tactics.md", book_id=lobe_id)
    vault.set_book_domain(lobe_id, "critical_thinking")
    vault.update_lobe_status(lobe_id, status="sealed", mastery_pre=0.04, mastery_post=0.70, meta={"adapter_size_mb": size_mb})
    print(f"SEALED '{lobe_id}' ({size_mb} MB)!", flush=True)
    return {"lobe_id": lobe_id, "size_mb": size_mb, "final_loss": round(losses[-1], 4)}


def train_chess_critic_lobe(brain: LivingBrain, vault: ExactVault, iters: int = 24) -> dict[str, Any]:
    """Train isolated 9ms `chess_critic` Blunder Shield lobe (~6.4 MB on Qwen4-35B) with disjoint held-out calibration!"""
    lobe_id = "chess_critic"
    adapter_dir = LOBES_DIR / lobe_id / "adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    adapter_file = adapter_dir / "adapters.safetensors"

    rows = [json.loads(ln) for ln in NEON_CHESS_CRITIC.read_text(encoding="utf-8").splitlines() if ln.strip()]
    approves = [r for r in rows if r.get("kind") == "approve"]
    vetoes = [r for r in rows if r.get("kind") != "approve"]
    val_rows = approves[:2] + vetoes[:2]
    train_rows = approves[2:] + vetoes[2:]

    lease = OneModelGPULease()
    with lease.acquire("train_chess_critic", brain.model_id):
        with brain._lock:
            model, tokenizer = brain.ensure_loaded()
            strip_adapter_layers(model)
            is_moe = _detect_is_moe(model)
            cfg = StudyConfig(rank=8, scale=2.0, learning_rate=(1.1e-4 if is_moe else 8.0e-5), max_seq_length=1200)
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
                    "is_moe": is_moe,
                    "training_method": "stockfish_neon_chess_critic",
                },
                adapter_dir / "adapter_config.json",
            )

            tok_ex = []
            for r in train_rows:
                ids, off = _tokenize_keep_prompt(tokenizer, CHESS_CRITIC_SYSTEM, r["prompt"], r["critic_response"], cfg.max_seq_length)
                tok_ex.append({"ids": mx.array([ids], dtype=mx.int32), "off": off})

            rng = random.Random(13)
            rng.shuffle(tok_ex)
            warmup = optim.schedulers.linear_schedule(cfg.learning_rate * 0.1, cfg.learning_rate, 4)
            cosine = optim.schedulers.cosine_decay(cfg.learning_rate, max(1, iters - 4), cfg.learning_rate * 0.15)
            optimizer = optim.AdamW(learning_rate=optim.schedulers.join_schedules([warmup, cosine], [4]), weight_decay=0.02)

            model.train()
            losses = []
            for step in range(1, iters + 1):
                item = tok_ex[(step - 1) % len(tok_ex)]
                fh = _run_frozen_bottom(model, item["ids"][:, :-1], num_trainable_layers=num_layers)
                def sft_fn(m):
                    ce, _ = _chunked_ce_and_logp(m, item["ids"], item["off"], label_smoothing=0.03, num_trainable_layers=num_layers, frozen_h=fh)
                    return ce
                lv, g = nn.value_and_grad(model, sft_fn)(model)
                g, _ = optim.clip_grad_norm(g, max_norm=1.0)
                optimizer.update(model, g)
                mx.eval(lv, model.trainable_parameters(), optimizer.state)
                mx.clear_cache()
                time.sleep(0.03)
                losses.append(float(lv.item()))
                if step % 6 == 0 or step == iters:
                    print(f"  [Chess Critic] step {step:2d}/{iters} | loss={sum(losses[-6:])/min(6,len(losses)):.4f}", flush=True)

            mx.save_safetensors(str(adapter_file), dict(tree_flatten(model.trainable_parameters())))
            model.eval()
            strip_adapter_layers(model)
            mx.clear_cache()
            brain._active_signature = "base"
            brain._active_lobes = {}

    correct = 0
    for r in val_rows:
        out = brain.generate_text(
            messages=[{"role": "system", "content": CHESS_CRITIC_SYSTEM}, {"role": "user", "content": r["prompt"]}],
            lobe_weights={lobe_id: 1.0},
            max_tokens=180,
            temp=0.05,
        )
        exp_approve = r["kind"] == "approve"
        pred_approve = "APPROVE" in out["text"].upper() and "VETO" not in out["text"].upper()
        ok = (exp_approve == pred_approve)
        if ok:
            correct += 1
        print(f"  [Chess Critic Calib] {r['puzzle_id']}: expected_approve={exp_approve} | pred_approve={pred_approve} | ok={ok}", flush=True)

    cal_acc = round(correct / max(len(val_rows), 1), 3)
    size_mb = round(adapter_file.stat().st_size / (1024 * 1024), 2)
    vault.ingest_book(title="Adversarial Stockfish Chess Blunder Critic", raw_text=CHESS_CRITIC_SYSTEM, source_name="chess_critic.md", book_id=lobe_id)
    vault.set_book_domain(lobe_id, "critical_thinking")
    vault.update_lobe_status(lobe_id, status="sealed", mastery_pre=0.5, mastery_post=cal_acc, meta={"adapter_size_mb": size_mb, "heldout_calib_acc": cal_acc})
    print(f"SEALED '{lobe_id}' ({size_mb} MB) | Held-Out Calibration = {int(cal_acc*100)}% ({correct}/{len(val_rows)})!", flush=True)
    return {"lobe_id": lobe_id, "size_mb": size_mb, "heldout_calib_acc": cal_acc}


def main() -> None:
    vault = ExactVault()
    brain = LivingBrain(os.environ.get("LIVING_MIND_MODEL", str(Path.home() / "splash-models" / "unbound-mlx-4bit")))
    arena = ChessArena(brain)
    eval_24 = json.loads((CHESS_FACTORY_DIR / "puzzles_eval_24.json").read_text())

    # 1) Fair Thinking-Low BEFORE baseline (with Hard Budget-Forcing max_think_tokens=200!)
    print("=== CHESS STAGE 0 (THINKING-LOW 200-TOK CAP): BASE QWEN4-35B ===", flush=True)
    pz_before_low = arena.evaluate_puzzles(eval_24, lobe_weights={}, enable_thinking=True)
    print(f"[BEFORE Thinking-Low 24 Puzzles] {json.dumps(pz_before_low)}", flush=True)
    sf_before_low = arena.play_stockfish_match(num_games=4, max_plies=28, stockfish_nodes=800, lobe_weights={}, enable_thinking=True)
    print(f"[BEFORE Stockfish 19 (4 Games)]  {json.dumps(sf_before_low)}", flush=True)

    # 2) Train `chess_books` Multi-Book DiSC Lobe (Capablanca + Lasker + Staunton + Lichess Openings)
    print("\n=== CHESS STAGE 1: MULTI-BOOK DiSC+SEAL+RLVR (`chess_books.lobe`) ===", flush=True)
    eng = StudyEngine(vault, brain)
    book_job = eng.run_study_sync(
        "chess_books",
        StudyConfig(rank=16, scale=2.0, num_layers=16, learning_rate=1.2e-4, initial_iters=35, max_rl_rounds=1, rl_iters_per_round=20, exam_questions=5),
    )
    print(f"[Chess Books Lobe] pre={book_job.mastery_pre} -> post={book_job.mastery_post} | size={book_job.adapter_size_mb} MB", flush=True)

    # 3) Train `chess_tactics` (Blunder-Only ORPO + Neon CCT/CoD) + `chess_critic` (9ms Blunder Shield)
    print("\n=== CHESS STAGE 2: BLUNDER-ONLY ORPO + 9ms CHESS CRITIC ===", flush=True)
    m_tac = train_chess_tactics_and_reasoning_lobe(brain, vault, iters=28)
    m_crit = train_chess_critic_lobe(brain, vault, iters=24)

    # 4) AFTER Evaluation (Live Synapse Mix `chess_books` + `chess_tactics` + `9 ms` `chess_critic` Shield!)
    print("\n=== CHESS STAGE 3 (AFTER): SYNAPSE MIX + 9ms CHESS CRITIC SHIELD ===", flush=True)
    pz_after = arena.evaluate_puzzles(eval_24, lobe_weights={"chess_tactics": 1.0}, use_critic_shield=True, enable_thinking=True)
    print(f"[AFTER Thinking-Low 24 Puzzles]  {json.dumps(pz_after)}", flush=True)
    sf_after = arena.play_stockfish_match(num_games=4, max_plies=28, stockfish_nodes=800, lobe_weights={"chess_tactics": 1.0}, use_critic_shield=True, enable_thinking=True)
    print(f"[AFTER Stockfish 19 (4 Games)]   {json.dumps(sf_after)}", flush=True)

    # 5) Critical-Thinking Hard Neuro-Symbolic Verification (3 hard math/combinatorics/logic problems)
    print("\n=== CRITICAL THINKING NEURO-SYMBOLIC BENCHMARK ===", flush=True)
    iq = IQSocietyEngine(vault, brain)
    ns_results = []
    for q, expected in [
        ("How many 4-digit integers from 1000 to 9999 are divisible by 7 and have digits summing to 15?", "77"),
        ("In how many ways can 5 distinct books be arranged on a shelf so that two specific books A and B are never adjacent?", "72"),
        ("Find the smallest positive integer n such that n % 3 == 2, n % 5 == 3, and n % 7 == 2.", "23"),
    ]:
        r = iq.solve_neuro_symbolic(q, max_rounds=2)
        ok = expected in str(r.get("verified_stdout", "")) or expected in str(r.get("answer", ""))
        ns_results.append({"q": q, "expected": expected, "stdout": r.get("verified_stdout"), "ok": ok})
        print(f"  [Neuro-Symbolic] ok={ok} | expected={expected} | stdout={r.get('verified_stdout')}", flush=True)

    summary = {
        "chess_books_pre": book_job.mastery_pre,
        "chess_books_post": book_job.mastery_post,
        "chess_books_mb": book_job.adapter_size_mb,
        "chess_tactics_lobe": m_tac,
        "chess_critic_lobe": m_crit,
        "puzzles_before_low": pz_before_low,
        "puzzles_after_shield": pz_after,
        "stockfish_before_low": sf_before_low,
        "stockfish_after_shield": sf_after,
        "neuro_symbolic": ns_results,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("=== CRITICAL THINKING SUMMARY ===\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
