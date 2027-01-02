#!/usr/bin/env python3
"""
bench_codebase_arch.py — 30-question closed-book codebase architecture benchmark
specifically targeting the living-mind repository itself.

Covers:
  - file ownership (which module owns which subsystem)
  - function / class definitions
  - port assignments and launcher wiring
  - router rules
  - cartridge / vault codec details
  - execution trace schema

Every question carries:
  1. `ground_truth` — the verified answer
  2. `verifiers`    — deterministic regexes (ALL must match a candidate answer)
  3. `grounding`    — checks against the LIVE source files that prove the answer
                      is accurate (verified in `--dry-run`, 0.0 GB GPU, no MLX import)

Usage:
  # CPU-only ground-truth self-check against live source files (no MLX import)
  PYTHONPATH=. LIVING_MIND_DATA=./data_qwen4 \
      .venv/bin/python benchmarks/bench_codebase_arch.py --dry-run

  # GPU evaluation later (lazy-imports MLX only in non-dry-run mode):
  ... --eval-mode base --output results/bench_codebase_arch_base.json
  ... --eval-mode lora --lobe codebase_arch
  ... --eval-mode compare --lobe codebase_arch
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Grounding check helpers (pure stdlib, text/AST only — never imports MLX)
# ---------------------------------------------------------------------------

def _read_source(rel_path: str) -> str:
    p = REPO_ROOT / rel_path
    if not p.exists():
        raise FileNotFoundError(f"missing source file: {rel_path}")
    return p.read_text(encoding="utf-8", errors="replace")


def _ast_find_assigned_container(tree: ast.AST, name: str) -> Any:
    """Find a module-level assignment `name = ...` and literal-evaluate its value."""
    for node in getattr(tree, "body", []):
        target_id = None
        value_node = None
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    target_id = t.id
                    value_node = node.value
                    break
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_id = node.target.id
            value_node = node.value
        if target_id != name or value_node is None:
            continue

        # frozenset({...}) / set([...]) / tuple / list literal
        if isinstance(value_node, ast.Call) and isinstance(value_node.func, ast.Name):
            if value_node.func.id in ("frozenset", "set", "tuple", "list") and value_node.args:
                return ast.literal_eval(value_node.args[0])
            if value_node.func.id == "frozenset" and not value_node.args:
                return ()
        return ast.literal_eval(value_node)
    raise LookupError(f"assignment to {name!r} not found")


def run_grounding_check(check: dict[str, Any], cache: dict[str, str]) -> tuple[bool, str]:
    rel = check["path"]
    if rel not in cache:
        try:
            cache[rel] = _read_source(rel)
        except FileNotFoundError as exc:
            return False, str(exc)
    src = cache[rel]

    if "regex" in check:
        flags = re.MULTILINE
        if check.get("dotall", False):
            flags |= re.DOTALL
        if check.get("ignore_case", False):
            flags |= re.IGNORECASE
        if re.search(check["regex"], src, flags) is None:
            return False, f"{rel}: regex not found: {check['regex']!r}"

    if "ast_var" in check:
        try:
            tree = ast.parse(src)
            val = _ast_find_assigned_container(tree, check["ast_var"])
            items = [str(x) for x in val]
        except Exception as exc:  # pragma: no cover - diagnostic path
            return False, f"{rel}: AST parse/lookup failed for {check['ast_var']}: {exc}"
        for needed in check.get("contains", []):
            if needed not in items:
                return False, f"{rel}: {check['ast_var']} missing expected item {needed!r}"
        for banned in check.get("not_contains", []):
            if banned in items:
                return False, f"{rel}: {check['ast_var']} unexpectedly contains {banned!r}"

    return True, "ok"


# ---------------------------------------------------------------------------
# The 30-question benchmark
# ---------------------------------------------------------------------------

BENCHMARK: list[dict[str, Any]] = [
    # ── File ownership (6) ────────────────────────────────────────────────
    {
        "id": "ARCH-01",
        "category": "file_ownership",
        "question": (
            "Which module owns the lossless Zstd vault, SQLite FTS5 lexical index, int8 semantic "
            "vectors, entity graph and HippoRAG 2 PPR search, and what is its main class?"
        ),
        "ground_truth": "living_mind/vault.py — class ExactVault.",
        "verifiers": [r"vault\.py", r"ExactVault"],
        "grounding": [
            {"path": "living_mind/vault.py", "regex": r"class ExactVault\b"},
            {"path": "living_mind/vault.py", "regex": r"zstd\.ZstdCompressor\(level=6\)"},
            {"path": "living_mind/vault.py", "regex": r"CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5"},
            {"path": "living_mind/vault.py", "regex": r"HippoRAG 2"},
        ],
    },
    {
        "id": "ARCH-02",
        "category": "file_ownership",
        "question": "Which module defines the CPU GuardedLobeRouter and what is the class name?",
        "ground_truth": "living_mind/router.py — class GuardedLobeRouter.",
        "verifiers": [r"router\.py", r"GuardedLobeRouter"],
        "grounding": [
            {"path": "living_mind/router.py", "regex": r"class GuardedLobeRouter\b"},
        ],
    },
    {
        "id": "ARCH-03",
        "category": "file_ownership",
        "question": (
            "Which module implements ShadowBuildForge ORPO training plus the headless Node VM "
            "checks for generated HTML games?"
        ),
        "ground_truth": (
            "living_mind/shadow_forge.py — class ShadowBuildForge, with run_headless_js_smoke "
            "and evaluate_game_html."
        ),
        "verifiers": [r"shadow_forge\.py", r"ShadowBuildForge"],
        "grounding": [
            {"path": "living_mind/shadow_forge.py", "regex": r"class ShadowBuildForge\b"},
            {"path": "living_mind/shadow_forge.py", "regex": r"def run_headless_js_smoke\b"},
            {"path": "living_mind/shadow_forge.py", "regex": r"def evaluate_game_html\b"},
        ],
    },
    {
        "id": "ARCH-04",
        "category": "file_ownership",
        "question": (
            "Which module defines the Book Studio FastAPI app (the ASGI target used by uvicorn) "
            "and what is the module path?"
        ),
        "ground_truth": "living_mind/server.py — app = FastAPI(...), launched as living_mind.server:app.",
        "verifiers": [r"server\.py", r"FastAPI", r"living_mind\.server:app|server:app"],
        "grounding": [
            {"path": "living_mind/server.py", "regex": r"app = FastAPI\("},
            {"path": "start.sh", "regex": r"living_mind\.server:app"},
        ],
    },
    {
        "id": "ARCH-05",
        "category": "file_ownership",
        "question": (
            "Which module implements IQSocietyEngine (two-hat society with monotonicity rollback "
            "guard and neuro-symbolic Python sandbox), and what are its two main methods?"
        ),
        "ground_truth": (
            "living_mind/iq_engine.py — class IQSocietyEngine with "
            "build_game_with_two_hat_society and solve_neuro_symbolic."
        ),
        "verifiers": [r"iq_engine\.py", r"IQSocietyEngine", r"solve_neuro_symbolic", r"build_game_with_two_hat_society"],
        "grounding": [
            {"path": "living_mind/iq_engine.py", "regex": r"class IQSocietyEngine\b"},
            {"path": "living_mind/iq_engine.py", "regex": r"def solve_neuro_symbolic\b"},
            {"path": "living_mind/iq_engine.py", "regex": r"def build_game_with_two_hat_society\b"},
        ],
    },
    {
        "id": "ARCH-06",
        "category": "file_ownership",
        "question": (
            "Which module and class enforce the strict one-model-at-a-time GPU lease using a "
            "crash-safe OS file lock?"
        ),
        "ground_truth": "living_mind/gpu_lease.py — class OneModelGPULease using fcntl.flock.",
        "verifiers": [r"gpu_lease\.py", r"OneModelGPULease", r"flock|fcntl"],
        "grounding": [
            {"path": "living_mind/gpu_lease.py", "regex": r"class OneModelGPULease\b"},
            {"path": "living_mind/gpu_lease.py", "regex": r"fcntl\.flock\(fd, fcntl\.LOCK_EX \| fcntl\.LOCK_NB\)"},
        ],
    },

    # ── Function / class definitions (6) ──────────────────────────────────
    {
        "id": "ARCH-07",
        "category": "function_definitions",
        "question": (
            "In living_mind/cartridge_codec.py, which function packs LoRA tensors into per-channel "
            "symmetric INT8 safetensors, and what output filename does it write?"
        ),
        "ground_truth": "save_cartridge_int8 — writes adapters.int8.safetensors.",
        "verifiers": [r"save_cartridge_int8", r"adapters\.int8\.safetensors"],
        "grounding": [
            {"path": "living_mind/cartridge_codec.py", "regex": r"def save_cartridge_int8\b"},
            {"path": "living_mind/cartridge_codec.py", "regex": r"adapter_dir / \"adapters\.int8\.safetensors\""},
        ],
    },
    {
        "id": "ARCH-08",
        "category": "function_definitions",
        "question": (
            "In living_mind/cartridge_codec.py, which function transparently loads either "
            "INT8-packed or legacy FP16/BF16 LoRA tensors?"
        ),
        "ground_truth": "load_cartridge_tensors(adapter_dir, dtype=None).",
        "verifiers": [r"load_cartridge_tensors"],
        "grounding": [
            {"path": "living_mind/cartridge_codec.py", "regex": r"def load_cartridge_tensors\b"},
        ],
    },
    {
        "id": "ARCH-09",
        "category": "function_definitions",
        "question": (
            "In living_mind/cartridge_codec.py, which function performs Gram L2 variance-preserving "
            "multi-LoRA normalization, and what is its default max_norm?"
        ),
        "ground_truth": "orthogonal_gain_normalize — default max_norm=1.05 (returns normalized weights and max_rho).",
        "verifiers": [r"orthogonal_gain_normalize", r"1\.05"],
        "grounding": [
            {"path": "living_mind/cartridge_codec.py", "regex": r"def orthogonal_gain_normalize\("},
            {"path": "living_mind/cartridge_codec.py", "regex": r"max_norm: float = 1\.05"},
        ],
    },
    {
        "id": "ARCH-10",
        "category": "function_definitions",
        "question": (
            "In living_mind/execution_trace.py, which function classifies a lobe, and which three "
            "strings can it return?"
        ),
        "ground_truth": (
            "classify_lobe — returns one of: critic, skill, factual_book."
        ),
        "verifiers": [r"classify_lobe", r"critic", r"skill", r"factual_book"],
        "grounding": [
            {"path": "living_mind/execution_trace.py", "regex": r"def classify_lobe\b"},
            {"path": "living_mind/execution_trace.py", "regex": r"return \"critic\""},
            {"path": "living_mind/execution_trace.py", "regex": r"return \"skill\""},
            {"path": "living_mind/execution_trace.py", "regex": r"return \"factual_book\""},
        ],
    },
    {
        "id": "ARCH-11",
        "category": "function_definitions",
        "question": (
            "In living_mind/execution_trace.py, which function selects the execution mode, and what "
            "are the four possible mode strings it returns?"
        ),
        "ground_truth": (
            "choose_execution_mode — base_only, single_full, skill_rank_stack, multiphase_sequential."
        ),
        "verifiers": [r"choose_execution_mode", r"base_only", r"single_full", r"skill_rank_stack", r"multiphase_sequential"],
        "grounding": [
            {"path": "living_mind/execution_trace.py", "regex": r"def choose_execution_mode\b"},
            {"path": "living_mind/execution_trace.py", "regex": r"\"base_only\""},
            {"path": "living_mind/execution_trace.py", "regex": r"\"single_full\""},
            {"path": "living_mind/execution_trace.py", "regex": r"\"skill_rank_stack\""},
            {"path": "living_mind/execution_trace.py", "regex": r"\"multiphase_sequential\""},
        ],
    },
    {
        "id": "ARCH-12",
        "category": "function_definitions",
        "question": (
            "In which module is the CPU KnOTS low-rank SVD lobe compressor defined, and what is "
            "the function name?"
        ),
        "ground_truth": "living_mind/daemon.py — compress_lobes_knots_svd.",
        "verifiers": [r"daemon\.py", r"compress_lobes_knots_svd"],
        "grounding": [
            {"path": "living_mind/daemon.py", "regex": r"def compress_lobes_knots_svd\b"},
        ],
    },

    # ── Port assignments & launcher (4) ───────────────────────────────────
    {
        "id": "ARCH-13",
        "category": "ports_launcher",
        "question": "Which localhost port does the Living Mind Book Studio (server.py / start.sh) use by default?",
        "ground_truth": "Port 8787 on 127.0.0.1.",
        "verifiers": [r"\b8787\b"],
        "grounding": [
            {"path": "living_mind/server.py", "regex": r"app = FastAPI\("},
            {"path": "start.sh", "regex": r"8787"},
            {"path": "run.py", "regex": r"port=8787"},
        ],
    },
    {
        "id": "ARCH-14",
        "category": "ports_launcher",
        "question": (
            "Which default port does the CPU-only DSH bridge (living_mind/dsh_bridge.py) listen on, "
            "and which environment variable overrides it?"
        ),
        "ground_truth": "Port 8788, overridden by LIVING_MIND_DSH_PORT.",
        "verifiers": [r"\b8788\b", r"LIVING_MIND_DSH_PORT"],
        "grounding": [
            {"path": "living_mind/dsh_bridge.py", "regex": r"LIVING_MIND_DSH_PORT\", \"8788\""},
            {"path": "living_mind/dsh_bridge.py", "regex": r"def health\(\):[\s\S]{0,200}mode.*cpu_bridge_zero_gpu"},
        ],
    },
    {
        "id": "ARCH-15",
        "category": "ports_launcher",
        "question": (
            "What default port and host does the OpenAI-compatible MLX gateway launcher "
            "(tools/run_living_mind_gateway.py) bind to?"
        ),
        "ground_truth": "Port 8791 on host 127.0.0.1 (endpoint base /v1).",
        "verifiers": [r"\b8791\b", r"127\.0\.0\.1"],
        "grounding": [
            {"path": "tools/run_living_mind_gateway.py", "regex": r"default=8791"},
            {"path": "tools/run_living_mind_gateway.py", "regex": r"host=\"127\.0\.0\.1\""},
        ],
    },
    {
        "id": "ARCH-16",
        "category": "ports_launcher",
        "question": (
            "Which launcher script provides `--gateway` mode, and which uvicorn ASGI target does "
            "its default Book Studio mode launch?"
        ),
        "ground_truth": "start.sh — `--gateway` mode runs tools/run_living_mind_gateway.py; default mode launches `uvicorn living_mind.server:app`.",
        "verifiers": [r"start\.sh", r"--gateway", r"living_mind\.server:app"],
        "grounding": [
            {"path": "start.sh", "regex": r"--gateway"},
            {"path": "start.sh", "regex": r"living_mind\.server:app"},
            {"path": "start.sh", "regex": r"tools/run_living_mind_gateway\.py"},
        ],
    },

    # ── Router rules (5) ──────────────────────────────────────────────────
    {
        "id": "ARCH-17",
        "category": "router_rules",
        "question": "What are the four `mode` strings that RouteDecision in living_mind/router.py can carry?",
        "ground_truth": "auto_multi, auto_single, base_only, manual_mix.",
        "verifiers": [r"auto_multi", r"auto_single", r"base_only", r"manual_mix"],
        "grounding": [
            {"path": "living_mind/router.py", "regex": r"mode: str\s+# \"auto_multi\", \"auto_single\", \"base_only\", \"manual_mix\""},
        ],
    },
    {
        "id": "ARCH-18",
        "category": "router_rules",
        "question": (
            "What is the default `threshold` value in the GuardedLobeRouter.route() signature "
            "(and the separate default stored on the RouteDecision dataclass)?"
        ),
        "ground_truth": "route() default threshold=0.72; RouteDecision dataclass default threshold=0.55.",
        "verifiers": [r"0\.72", r"0\.55"],
        "grounding": [
            {"path": "living_mind/router.py", "regex": r"def route\([\s\S]{0,250}threshold: float = 0\.72"},
            {"path": "living_mind/router.py", "regex": r"threshold: float = 0\.55"},
        ],
    },
    {
        "id": "ARCH-19",
        "category": "router_rules",
        "question": (
            "Which regex constant in living_mind/router.py marks non-scripture literature that must "
            "not wake kjv_* lobes, and name at least four of its cues?"
        ),
        "ground_truth": (
            "NON_SCRIPTURE_LIT — cues: paradise lost, milton, dante, inferno, faust, divine comedy, "
            "screwtape, good omens."
        ),
        "verifiers": [r"NON_SCRIPTURE_LIT", r"paradise lost", r"milton", r"dante", r"inferno"],
        "grounding": [
            {"path": "living_mind/router.py", "regex": r"NON_SCRIPTURE_LIT = re\.compile\(r\"paradise lost\|milton\|dante\|inferno\|faust\|divine comedy\|screwtape\|good omens\""},
        ],
    },
    {
        "id": "ARCH-20",
        "category": "router_rules",
        "question": (
            "Is the word \"devil\" a member of STRONG_SCRIPTURE_CUES in living_mind/router.py, "
            "and why does that matter?"
        ),
        "ground_truth": (
            "No — \"devil\" is deliberately NOT in STRONG_SCRIPTURE_CUES so coding queries like "
            "'debug the devil of a memory leak in python' do not falsely wake kjv lobes; do not re-add it."
        ),
        "verifiers": [r"\bno\b|not\b|excluded|absent", r"devil", r"STRONG_SCRIPTURE_CUES"],
        "grounding": [
            {
                "path": "living_mind/router.py",
                "ast_var": "STRONG_SCRIPTURE_CUES",
                "contains": ["bible", "kjv", "lucifer", "nehushtan"],
                "not_contains": ["devil"],
            },
        ],
    },
    {
        "id": "ARCH-21",
        "category": "router_rules",
        "question": (
            "In the GuardedLobeRouter design, how many dense semantic prototypes (centroids) are "
            "used per cartridge, and what Okapi BM25 k1 and b parameters are used?"
        ),
        "ground_truth": "M=8 centroids per cartridge; BM25 k1=1.2 and b=0.75.",
        "verifiers": [r"\b8\b", r"1\.2", r"0\.75"],
        "grounding": [
            {"path": "living_mind/router.py", "regex": r"M=8 centroids/cartridge"},
            {"path": "living_mind/router.py", "regex": r"k1=1\.2, b=0\.75"},
        ],
    },

    # ── Codec details (5) ─────────────────────────────────────────────────
    {
        "id": "ARCH-22",
        "category": "codec_details",
        "question": (
            "In save_cartridge_int8 (living_mind/cartridge_codec.py), what tensor key suffixes store "
            "the quantized data and the per-channel scale, and what filename is written?"
        ),
        "ground_truth": (
            "Keys are stored as `<name>.__q` (INT8) and `<name>.__s` (FP16 scale) in "
            "adapters.int8.safetensors."
        ),
        "verifiers": [r"\.__q", r"\.__s", r"adapters\.int8\.safetensors"],
        "grounding": [
            {"path": "living_mind/cartridge_codec.py", "regex": r'packed\[f"\{k\}\.__q"\]'},
            {"path": "living_mind/cartridge_codec.py", "regex": r'packed\[f"\{k\}\.__s"\]'},
            {"path": "living_mind/cartridge_codec.py", "regex": r"adapters\.int8\.safetensors"},
        ],
    },
    {
        "id": "ARCH-23",
        "category": "codec_details",
        "question": (
            "When no explicit dtype is given, what MLX dtype does load_cartridge_tensors cast the "
            "loaded adapter tensors to?"
        ),
        "ground_truth": "mx.bfloat16.",
        "verifiers": [r"bfloat16"],
        "grounding": [
            {"path": "living_mind/cartridge_codec.py", "regex": r"target_dtype = dtype if dtype is not None else mx\.bfloat16"},
        ],
    },
    {
        "id": "ARCH-24",
        "category": "codec_details",
        "question": (
            "What anchor layers does ANCHOR_LAYERS_QWEN4 define for the Arrow–LoGo spectral signature, "
            "what is the default top_m, and to which file is the signature saved?"
        ),
        "ground_truth": (
            "ANCHOR_LAYERS_QWEN4 = (27, 31, 33, 35); default top_m=4; saved to spectral_sig.npz "
            "(in the lobe directory alongside adapters/)."
        ),
        "verifiers": [r"27", r"31", r"33", r"35", r"top_m\s*=\s*4|\btop.?m\b.*\b4\b|\b4\b.*top", r"spectral_sig\.npz"],
        "grounding": [
            {"path": "living_mind/cartridge_codec.py", "regex": r"ANCHOR_LAYERS_QWEN4 = \(27, 31, 33, 35\)"},
            {"path": "living_mind/cartridge_codec.py", "regex": r"top_m: int = 4"},
            {"path": "living_mind/cartridge_codec.py", "regex": r"spectral_sig\.npz"},
        ],
    },
    {
        "id": "ARCH-25",
        "category": "codec_details",
        "question": "At what compression level does ExactVault (living_mind/vault.py) compress raw book bytes with Zstd?",
        "ground_truth": "Zstd level 6 (zstd.ZstdCompressor(level=6)).",
        "verifiers": [r"level\s*=?\s*6|\b6\b"],
        "grounding": [
            {"path": "living_mind/vault.py", "regex": r"zstd\.ZstdCompressor\(level=6\)"},
        ],
    },
    {
        "id": "ARCH-26",
        "category": "codec_details",
        "question": (
            "How does quantize_int8 in living_mind/vault.py store a passage embedding (clamp range, "
            "dtype, and accompanying value)?"
        ),
        "ground_truth": (
            "Normalizes the float32 vector, divides by scale = max_abs/127, clamps to [-127, 127], "
            "stores as int8 bytes plus a float scale (emb_int8 + emb_scale); dequantize_int8 multiplies int8 by scale."
        ),
        "verifiers": [r"int8", r"-?127", r"scale"],
        "grounding": [
            {"path": "living_mind/vault.py", "regex": r"def quantize_int8\(vec: np\.ndarray\) -> tuple\[bytes, float\]:"},
            {"path": "living_mind/vault.py", "regex": r"np\.clip\(np\.round\(arr / scale\), -127, 127\)\.astype\(np\.int8\)"},
            {"path": "living_mind/vault.py", "regex": r"def dequantize_int8\(blob: bytes, scale: float\) -> np\.ndarray:"},
        ],
    },

    # ── Trace schema (4) ──────────────────────────────────────────────────
    {
        "id": "ARCH-27",
        "category": "trace_schema",
        "question": (
            "Which function appends each execution trace to disk, and what relative path (under "
            "DATA_DIR) does it write to?"
        ),
        "ground_truth": (
            "append_live_trace writes to traces/live_execution.jsonl under DATA_DIR "
            "(DATA_DIR/traces/live_execution.jsonl)."
        ),
        "verifiers": [r"append_live_trace", r"live_execution\.jsonl"],
        "grounding": [
            {"path": "living_mind/execution_trace.py", "regex": r"def append_live_trace\b"},
            {"path": "living_mind/execution_trace.py", "regex": r"tdir = DATA_DIR / \"traces\""},
            {"path": "living_mind/execution_trace.py", "regex": r"return tdir / \"live_execution\.jsonl\""},
        ],
    },
    {
        "id": "ARCH-28",
        "category": "trace_schema",
        "question": (
            "In build_execution_trace (living_mind/execution_trace.py), what two values can the "
            "top-level `rag_mode` field take and what inputs map to them?"
        ),
        "ground_truth": (
            "no_rag_pure_weights when rag_mode == 'pure_weights', otherwise lora_plus_vault."
        ),
        "verifiers": [r"no_rag_pure_weights", r"lora_plus_vault", r"pure_weights"],
        "grounding": [
            {"path": "living_mind/execution_trace.py", "regex": r"\"rag_mode\": \"no_rag_pure_weights\" if rag_mode == \"pure_weights\" else \"lora_plus_vault\""},
        ],
    },
    {
        "id": "ARCH-29",
        "category": "trace_schema",
        "question": (
            "What format does the `trace_id` field of a trace have in living_mind/execution_trace.py?"
        ),
        "ground_truth": "The first 10 hex characters of a uuid4 (uuid.uuid4().hex[:10]).",
        "verifiers": [r"uuid", r"\b10\b", r"hex"],
        "grounding": [
            {"path": "living_mind/execution_trace.py", "regex": r"\"trace_id\": uuid\.uuid4\(\)\.hex\[:10\]"},
        ],
    },
    {
        "id": "ARCH-30",
        "category": "trace_schema",
        "question": (
            "List at least five fields of each entry in the trace's `adapters_pulled` array and "
            "name three other top-level keys of the trace dict."
        ),
        "ground_truth": (
            "adapters_pulled entries include: lobe_id, title, lobe_class, format, size_mb, weight, "
            "router_score, router_reasons. Top-level keys include: trace_id, timestamp, query, "
            "rag_mode, router, adapters_pulled, gpu_activation, vault_reads, phases, totals."
        ),
        "verifiers": [
            r"lobe_id", r"lobe_class", r"format", r"size_mb", r"weight",
            r"router_score|router_reasons",
            r"gpu_activation", r"vault_reads", r"totals",
        ],
        "grounding": [
            {"path": "living_mind/execution_trace.py", "regex": r"\"lobe_id\": bid"},
            {"path": "living_mind/execution_trace.py", "regex": r"\"lobe_class\": meta\[\"lobe_class\"\]"},
            {"path": "living_mind/execution_trace.py", "regex": r"\"router_reasons\": a\.get\(\"reasons\"\)"},
            {"path": "living_mind/execution_trace.py", "regex": r"\"gpu_activation\": \{"},
            {"path": "living_mind/execution_trace.py", "regex": r"\"vault_reads\": \{"},
            {"path": "living_mind/execution_trace.py", "regex": r"\"totals\": \{"},
        ],
    },
]


assert len(BENCHMARK) == 30, f"expected 30 questions, found {len(BENCHMARK)}"
assert len({q["id"] for q in BENCHMARK}) == 30, "duplicate question ids"


def verify_answer(item: dict[str, Any], answer: str) -> tuple[bool, list[str]]:
    """Deterministic verifier: every regex in `verifiers` must match (case-insensitive)."""
    failures: list[str] = []
    for pattern in item["verifiers"]:
        if re.search(pattern, answer or "", flags=re.IGNORECASE | re.DOTALL) is None:
            failures.append(pattern)
    return (len(failures) == 0), failures


# ---------------------------------------------------------------------------
# Dry-run: verify ground truth answers against LIVE source files
# ---------------------------------------------------------------------------

def run_dry_run(verbose: bool = True) -> tuple[int, int, dict[str, Any]]:
    cache: dict[str, str] = {}
    passed = 0
    details: list[dict[str, Any]] = []
    for idx, item in enumerate(BENCHMARK, start=1):
        errors: list[str] = []

        # 1. Ground truth answer must satisfy its own verifier regexes.
        ver_ok, ver_failures = verify_answer(item, item["ground_truth"])
        if not ver_ok:
            errors.append(f"ground_truth fails own verifiers: {ver_failures}")

        # 2. Grounding checks must all match the live repository source files.
        for check in item["grounding"]:
            ok, msg = run_grounding_check(check, cache)
            if not ok:
                errors.append(msg)

        ok_all = not errors
        if ok_all:
            passed += 1
        if verbose:
            status = "OK  " if ok_all else "FAIL"
            print(f"[{idx:02d}/30] {status} {item['id']} ({item['category']})")
            if errors:
                for e in errors:
                    print(f"          -> {e}")
        details.append({"id": item["id"], "ok": ok_all, "errors": errors})

    return passed, len(BENCHMARK), {"questions": details}


# ---------------------------------------------------------------------------
# Non-dry-run evaluation (GPU; lazy-imports MLX only when invoked)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are answering a closed-book architecture exam about the living-mind Python repository "
    "(files under living_mind/, tools/, start.sh). Answer concisely and name exact file paths, "
    "class names, function names, constants, port numbers and schema fields. Do not explain at length."
)


def _format_question(item: dict[str, Any]) -> str:
    return f"[{item['id']}] {item['question']}"


def _eval_one_mode(mode: str, args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate 30 questions with base or LoRA weights. GPU execution path only."""
    from living_mind.gpu_lease import OneModelGPULease
    from living_mind.brain import LivingBrain
    from living_mind.config import DEFAULT_MODEL_ID

    model_id = getattr(args, "model", None) or DEFAULT_MODEL_ID
    lobe_weights = {args.lobe: 1.0} if mode == "lora" else {}
    lease = OneModelGPULease()

    rows: list[dict[str, Any]] = []
    with lease.acquire(role=f"bench_codebase_arch_{mode}", model_id=model_id):
        brain = LivingBrain(model_id=model_id)
        for item in BENCHMARK:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _format_question(item)},
            ]
            out = brain.generate_text(
                messages,
                lobe_weights=lobe_weights,
                max_tokens=args.max_tokens,
                temp=0.0,
                enable_thinking=False,
            )
            answer = out.get("text", "")
            ok, failures = verify_answer(item, answer)
            rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "passed": ok,
                    "failed_verifiers": failures,
                    "answer": answer,
                    "elapsed_s": out.get("elapsed_s"),
                }
            )

    passed = sum(1 for r in rows if r["passed"])
    return {
        "mode": mode,
        "model_id": model_id,
        "lobe_weights": lobe_weights,
        "passed": passed,
        "total": len(BENCHMARK),
        "accuracy": round(passed / len(BENCHMARK), 4),
        "rows": rows,
    }


def run_eval(args: argparse.Namespace) -> int:
    mode = args.eval_mode
    if mode == "base":
        results = [_eval_one_mode("base", args)]
    elif mode == "lora":
        results = [_eval_one_mode("lora", args)]
    elif mode == "compare":
        results = [_eval_one_mode("base", args), _eval_one_mode("lora", args)]
    else:
        print(f"Unknown eval mode: {mode}", file=sys.stderr)
        return 2

    for res in results:
        print(f"[{res['mode']}] {res['passed']}/{res['total']} ({res['accuracy'] * 100:.1f}%)")
        for row in res["rows"]:
            mark = "PASS" if row["passed"] else "FAIL"
            print(f"  {mark} {row['id']}")
            if not row["passed"]:
                print(f"       missing: {row['failed_verifiers']}")
                print(f"       answer: {row['answer'][:240]!r}")

    payload = {
        "benchmark": "bench_codebase_arch",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": results,
    }
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Living Mind 30-question closed-book codebase architecture benchmark"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="CPU-only (0.0 GB GPU, no MLX import): verify all 30 ground truths against live source files.",
    )
    p.add_argument(
        "--eval-mode",
        choices=["base", "lora", "compare"],
        default=None,
        help="GPU evaluation mode (lazy-imports MLX; never used by --dry-run).",
    )
    p.add_argument("--lobe", type=str, default="codebase_arch", help="Lobe id to activate in lora/compare mode.")
    p.add_argument("--model", type=str, default=None, help="Model id override for eval modes.")
    p.add_argument("--max-tokens", type=int, default=180, help="Max generated tokens per question.")
    p.add_argument("--output", type=str, default=None, help="Optional JSON report path for eval modes.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.dry_run:
        passed, total, _ = run_dry_run(verbose=True)
        print(f"\nDry-run self-check: {passed}/{total} ground-truth questions verified against live source files (GPU: 0.0 GB, MLX not imported).")
        if passed == total:
            print("RESULT: 30/30 PASS — all ground-truth answers match live codebase.")
            return 0
        print("RESULT: FAIL — fix failing questions/verifiers until 30/30 pass.")
        return 1

    if args.eval_mode:
        return run_eval(args)

    print("Nothing to do. Pass --dry-run (CPU self-check) or --eval-mode base|lora|compare.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
