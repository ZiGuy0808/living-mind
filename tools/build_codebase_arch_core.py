#!/usr/bin/env python3
"""Build an Arch-Core multi-angle study deck + compact SQLite FTS5 symbol index.

CPU-only (no MLX). Inspects the living-mind repo and emits:
  - Arch-Core dataset (JSONL): ~250-350 invariants expanded 8x into multi-angle QA cards
  - SQLite FTS5 symbol index for selective symbol lookup

Anti-leak: enforces 0 normalized/10-gram overlap against benchmarks/bench_codebase_arch.py.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
_NGRAM_SIZE = 10
_CODE_SUFFIXES = {".py", ".sh"}
_SKIP_DIRS = {
    ".git", ".venv", "venv", "env", "node_modules", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", "dist", "build", "swarm", "data_factory", "frontier_logs", ".pids",
}
_BENCH_REL = Path("benchmarks/bench_codebase_arch.py")


def normalize_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def _ngrams(text: str, n: int = _NGRAM_SIZE) -> set[tuple[str, ...]]:
    toks = normalize_text(text).split()
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _clean(text: Any) -> str:
    return " ".join(str(text).split())


class AntiLeakFilter:
    """Rejects cards overlapping held-out questions by >=10-gram or normalized prompt."""

    def __init__(self, questions: Iterable[str], ngram_size: int = _NGRAM_SIZE):
        self.questions = [str(q) for q in questions if str(q).strip()]
        self.ngram_size = ngram_size
        self.question_ngrams: set[tuple[str, ...]] = set()
        self.normalized_questions: list[str] = []
        for q in self.questions:
            self.question_ngrams |= _ngrams(q, ngram_size)
            nq = normalize_text(q)
            if nq:
                self.normalized_questions.append(nq)

    def leak_reason(self, prompt: str, completion: str) -> str | None:
        norm_prompt = normalize_text(prompt)
        if norm_prompt:
            for nq in self.normalized_questions:
                if norm_prompt == nq or nq in norm_prompt:
                    return "normalized_prompt_match"
        combined = f"{prompt} {completion}"
        if self.question_ngrams:
            overlap = _ngrams(combined, self.ngram_size) & self.question_ngrams
            if overlap:
                return "ngram_overlap"
        return None

    def filter_cards(self, cards: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
        kept: list[dict[str, str]] = []
        filtered = 0
        for card in cards:
            if self.leak_reason(card["prompt"], card["completion"]):
                filtered += 1
                continue
            kept.append(card)
        return kept, filtered


def load_benchmark_questions(bench_path: Path) -> list[str]:
    """Extract held-out question strings from a benchmark .py that defines BENCHMARK = [...]."""
    if not bench_path.exists():
        return []
    source = bench_path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source)
    for node in tree.body:
        target_names: list[str] = []
        value_node: ast.AST | None = None
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    target_names.append(target.id)
            value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_names.append(node.target.id)
            value_node = node.value
        if "BENCHMARK" in target_names and value_node is not None:
            try:
                raw = ast.literal_eval(value_node)
            except Exception:
                return []
            questions: list[str] = []
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict) and isinstance(item.get("question"), str):
                        questions.append(item["question"])
            return questions
    # fallback: regex
    return re.findall(r'"question"\s*:\s*"([^"]+)"', source)

# ---------------------------------------------------------------------------
# Repo scan / symbol index
# ---------------------------------------------------------------------------

def _should_skip(path: Path, repo_root: Path) -> bool:
    rel = path.relative_to(repo_root)
    if any(part in _SKIP_DIRS or part.startswith("data") for part in rel.parts[:-1]):
        return True
    if rel == _BENCH_REL:
        return True
    if "frontier_logs" in rel.parts or "swarm" in rel.parts:
        return True
    return False


def iter_target_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    # living_mind/*.py and tools/*.py and start.sh (per brief)
    for folder in ("living_mind", "tools"):
        base = repo_root / folder
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix == ".py" and not _should_skip(p, repo_root):
                files.append(p)
    start_sh = repo_root / "start.sh"
    if start_sh.exists():
        files.append(start_sh)
    # de-dupe
    seen: set[Path] = set()
    out: list[Path] = []
    for p in files:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        out.append(p)
    return out


def _py_signature(node: ast.AST, source: str) -> str:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = []
        for a in node.args.args:
            args.append(a.arg)
        if node.args.vararg:
            args.append("*" + node.args.vararg.arg)
        for a in node.args.kwonlyargs:
            args.append(a.arg)
        if node.args.kwarg:
            args.append("**" + node.args.kwarg.arg)
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        return f"{prefix} {node.name}({', '.join(args)})"
    if isinstance(node, ast.ClassDef):
        bases = []
        for b in node.bases:
            try:
                bases.append(ast.unparse(b))
            except Exception:
                pass
        return f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
    return ""


def extract_symbols_from_python(path: Path, repo_root: Path) -> list[dict[str, Any]]:
    rel = str(path.relative_to(repo_root))
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    try:
        tree = ast.parse(source)
    except Exception:
        return []
    symbols: list[dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_") and not node.name.startswith("__"):
                # keep private? better include; index should be useful. but skip dunder helpers except __init__
                if node.name != "__init__":
                    pass
            symbols.append({
                "file": rel,
                "line": node.lineno,
                "kind": "function",
                "name": node.name,
                "signature": _py_signature(node, source),
                "docstring": _clean(ast.get_docstring(node) or "")[:400],
            })
        elif isinstance(node, ast.ClassDef):
            symbols.append({
                "file": rel,
                "line": node.lineno,
                "kind": "class",
                "name": node.name,
                "signature": _py_signature(node, source),
                "docstring": _clean(ast.get_docstring(node) or "")[:400],
            })
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id.isupper():
                    try:
                        val = ast.literal_eval(node.value)
                        val_s = repr(val)
                    except Exception:
                        try:
                            val_s = ast.unparse(node.value)
                        except Exception:
                            val_s = "<expr>"
                    symbols.append({
                        "file": rel,
                        "line": node.lineno,
                        "kind": "constant",
                        "name": t.id,
                        "signature": f"{t.id} = {val_s[:200]}",
                        "docstring": "",
                    })
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            if name.isupper():
                val_s = ""
                if node.value is not None:
                    try:
                        val_s = repr(ast.literal_eval(node.value))
                    except Exception:
                        try:
                            val_s = ast.unparse(node.value)
                        except Exception:
                            val_s = ""
                symbols.append({
                    "file": rel,
                    "line": node.lineno,
                    "kind": "constant",
                    "name": name,
                    "signature": f"{name} = {val_s[:200]}" if val_s else name,
                    "docstring": "",
                })
    return symbols


def extract_symbols_from_shell(path: Path, repo_root: Path) -> list[dict[str, Any]]:
    rel = str(path.relative_to(repo_root))
    symbols: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return []
    for i, line in enumerate(lines, start=1):
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(\)\s*\{", line)
        if m:
            symbols.append({
                "file": rel, "line": i, "kind": "function", "name": m.group(1),
                "signature": f"{m.group(1)}() {{ ... }}", "docstring": "",
            })
            continue
        m = re.match(r"^([A-Z][A-Z0-9_]{2,})=(.+)$", line)
        if m:
            symbols.append({
                "file": rel, "line": i, "kind": "constant", "name": m.group(1),
                "signature": f"{m.group(1)}={m.group(2)[:200]}", "docstring": "",
            })
    return symbols


def collect_symbols(repo_root: Path) -> list[dict[str, Any]]:
    symbols: list[dict[str, Any]] = []
    for path in iter_target_files(repo_root):
        if path.suffix == ".py":
            symbols.extend(extract_symbols_from_python(path, repo_root))
        elif path.suffix == ".sh":
            symbols.extend(extract_symbols_from_shell(path, repo_root))
    # stable order
    symbols.sort(key=lambda s: (s["file"], s["line"], s["name"]))
    return symbols


def build_symbol_index_db(symbols: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    conn = sqlite3.connect(str(out_path))
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute(
            """
            CREATE TABLE symbols (
                id INTEGER PRIMARY KEY,
                file TEXT NOT NULL,
                line INTEGER NOT NULL,
                kind TEXT NOT NULL,
                name TEXT NOT NULL,
                signature TEXT NOT NULL,
                docstring TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE VIRTUAL TABLE symbols_fts USING fts5(
                name, signature, docstring, file, kind,
                content='symbols', content_rowid='id'
            )
            """
        )
        for s in symbols:
            cur.execute(
                "INSERT INTO symbols(file,line,kind,name,signature,docstring) VALUES (?,?,?,?,?,?)",
                (s["file"], s["line"], s["kind"], s["name"], s["signature"], s["docstring"]),
            )
            rowid = cur.lastrowid
            cur.execute(
                "INSERT INTO symbols_fts(rowid,name,signature,docstring,file,kind) VALUES (?,?,?,?,?,?)",
                (rowid, s["name"], s["signature"], s["docstring"], s["file"], s["kind"]),
            )
        conn.commit()
    finally:
        conn.close()


def lookup_symbol(db_path: str | Path, query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Fast FTS5 symbol lookup. Returns rows with file/line/kind/name/signature/docstring."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        # Prefer FTS MATCH; fall back to LIKE for odd queries.
        rows: list[dict[str, Any]] = []
        q = (query or "").strip()
        if not q:
            return []
        try:
            # Quote tokens for FTS safety
            fts_q = " OR ".join(re.findall(r"[A-Za-z0-9_]+", q)) or q
            cur.execute(
                """
                SELECT s.file, s.line, s.kind, s.name, s.signature, s.docstring
                FROM symbols_fts f
                JOIN symbols s ON s.id = f.rowid
                WHERE symbols_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_q, limit),
            )
            rows = [dict(r) for r in cur.fetchall()]
        except Exception:
            like = f"%{q}%"
            cur.execute(
                """
                SELECT file,line,kind,name,signature,docstring
                FROM symbols
                WHERE name LIKE ? OR signature LIKE ? OR docstring LIKE ? OR file LIKE ?
                ORDER BY (name = ?) DESC, file, line
                LIMIT ?
                """,
                (like, like, like, like, q, limit),
            )
            rows = [dict(r) for r in cur.fetchall()]
        return rows
    finally:
        conn.close()

# ---------------------------------------------------------------------------
# Invariant extraction & 8x multi-angle expansion
# ---------------------------------------------------------------------------

def _module_responsibility(file: str) -> str:
    # lightweight responsibility map (curated, non-leaky phrasing)
    base = Path(file).name
    hints = {
        "vault.py": "lossless Zstd storage, quad-hybrid search (FTS5 + int8 + entity graph + HippoRAG PPR), temporal edges, quote verifier",
        "router.py": "CPU guarded lobe router (~5-8ms) and X-Ray candidate table",
        "brain.py": "MLX model lifecycle, 10ms hot-swap, exact rank-stack synapse mixer, weight X-Ray, fuse",
        "study_engine.py": "SEAL focal/bidirectional QA, DiSC top-K JS-KL context distillation, closed-book RLVR exam + rollback, dreams",
        "shadow_forge.py": "Shadow-Build ORPO, 6-frame headless Node VM verifier, Metal-kernel chunked ORPO, playable arena",
        "critic_forge.py": "execution-grounded DeepSeek critic and taste distillation (deepseek_critic.lobe)",
        "iq_engine.py": "10ms two-hat society, hard monotonicity rollback guard, neuro-symbolic python sandbox",
        "daemon.py": "zero-click data/inbox watcher, durable SQLite WAL queue, CPU KnOTS low-rank SVD compressor",
        "gpu_lease.py": "crash-safe fcntl.flock strict one-model-at-a-time GPU lease",
        "server.py": "FastAPI server + Neural Lab & V3 Forge/IQ dashboard endpoints",
        "cartridge_codec.py": "INT8 cartridge codec, anchor layers, and tensor pack/unpack helpers",
        "execution_trace.py": "execution trace schema and execution-mode classification",
        "config.py": "centralized paths/config constants for Living Mind data and runtime",
        "start.sh": "launcher wiring for Living Mind services and local startup orchestration",
    }
    return hints.get(base, f"source module {file}")


def symbol_to_invariant(sym: dict[str, Any]) -> dict[str, Any]:
    return {
        "subject": sym["name"],
        "kind": sym["kind"],
        "file": sym["file"],
        "line": sym["line"],
        "signature": sym["signature"],
        "docstring": sym["docstring"],
        "responsibility": _module_responsibility(sym["file"]),
    }


def curated_invariants(repo_root: Path) -> list[dict[str, Any]]:
    """Curated architectural invariants grounded in source files."""
    facts: list[dict[str, Any]] = []

    def add(subject: str, fact: str, source_file: str, kind: str = "arch_invariant") -> None:
        facts.append({
            "subject": subject, "kind": kind, "file": source_file, "line": 0,
            "signature": subject, "docstring": fact, "responsibility": fact,
            "curated_fact": fact,
        })

    # GPU lease protocol
    gpu = repo_root / "living_mind/gpu_lease.py"
    if gpu.exists():
        txt = gpu.read_text(encoding="utf-8", errors="replace")
        if "fcntl.flock" in txt:
            add("GPU lease lock primitive", "OneModelGPULease uses crash-safe fcntl.flock for exclusive GPU ownership.", "living_mind/gpu_lease.py")
        if "clear_cache" in txt:
            add("GPU lease memory cleanup", "On release the GPU lease flushes Metal cache and runs Python GC to reclaim unified memory.", "living_mind/gpu_lease.py")
        if "gpu_lease.lock" in txt:
            add("GPU lease lock file", "The durable GPU lease lock file is data/gpu_lease.lock (GPU_LEASE_FILE).", "living_mind/gpu_lease.py")

    # Router
    router = repo_root / "living_mind/router.py"
    if router.exists():
        txt = router.read_text(encoding="utf-8", errors="replace")
        if "GuardedLobeRouter" in txt:
            add("Router role", "GuardedLobeRouter performs CPU-guarded lobe routing and exposes a candidate X-Ray table.", "living_mind/router.py")
        m = re.search(r"BM25 k1=([0-9.]+)", txt)
        if m:
            add("Router BM25 k1", f"GuardedLobeRouter BM25 uses k1={m.group(1)}.", "living_mind/router.py")
        m = re.search(r"b=([0-9.]+)", txt)
        if m:
            add("Router BM25 b", f"GuardedLobeRouter BM25 uses b={m.group(1)}.", "living_mind/router.py")

    # Codec
    codec = repo_root / "living_mind/cartridge_codec.py"
    if codec.exists():
        txt = codec.read_text(encoding="utf-8", errors="replace")
        if ".__q" in txt and ".__s" in txt:
            add("INT8 codec tensor keys", "INT8 cartridge codec stores quantized tensors as .__q and per-channel scales as .__s.", "living_mind/cartridge_codec.py")
        if "adapters.int8.safetensors" in txt:
            add("INT8 codec filename", "Packed INT8 cartridge tensors are written to adapters.int8.safetensors.", "living_mind/cartridge_codec.py")
        m = re.search(r"ANCHOR_LAYERS_QWEN4\s*=\s*\(([^)]+)\)", txt)
        if m:
            add("Qwen4 anchor layers", f"ANCHOR_LAYERS_QWEN4 is ({m.group(1)}).", "living_mind/cartridge_codec.py")

    # Study engine
    study = repo_root / "living_mind/study_engine.py"
    if study.exists():
        txt = study.read_text(encoding="utf-8", errors="replace")
        if "run_study_sync" in txt:
            add("Study engine entrypoint", "StudyEngine.run_study_sync executes the study loop; start_study_async schedules it.", "living_mind/study_engine.py")
        if "AntiLeak" in txt or "leak" in txt.lower():
            add("Study engine anti-leak", "Study engine enforces anti-leak checks so held-out exam questions do not contaminate study material.", "living_mind/study_engine.py")

    # Brain
    brain = repo_root / "living_mind/brain.py"
    if brain.exists():
        txt = brain.read_text(encoding="utf-8", errors="replace")
        if "activate_lobes" in txt:
            add("Brain hot-swap", "LivingBrain.activate_lobes performs hot-swap of active lobes on the loaded model.", "living_mind/brain.py")
        if "strip_adapter_layers" in txt:
            add("Brain adapter strip", "LivingBrain.strip_adapter_layers removes adapter layers to restore base weights (zero-forgetting isolation).", "living_mind/brain.py")

    # Vault
    vault = repo_root / "living_mind/vault.py"
    if vault.exists():
        txt = vault.read_text(encoding="utf-8", errors="replace")
        if "ExactVault" in txt:
            add("Vault role", "ExactVault provides lossless Zstd storage and quad-hybrid search (FTS5, int8, entity graph, HippoRAG PPR).", "living_mind/vault.py")

    # Daemon
    daemon = repo_root / "living_mind/daemon.py"
    if daemon.exists():
        txt = daemon.read_text(encoding="utf-8", errors="replace")
        if "compress_lobes_knots_svd" in txt:
            add("Daemon KnOTS compression", "daemon.compress_lobes_knots_svd performs CPU low-rank SVD compression for lobes.", "living_mind/daemon.py")

    # Server routes (grounded)
    server = repo_root / "living_mind/server.py"
    if server.exists():
        txt = server.read_text(encoding="utf-8", errors="replace")
        for route in ["/api/books", "/api/chat", "/api/daemon", "/api/iq", "/api/lobes/knots_compress", "/api/forge/runs"]:
            if route in txt:
                add(f"Server route {route}", f"FastAPI server exposes route prefix/path containing {route}.", "living_mind/server.py")

    # start.sh
    start = repo_root / "start.sh"
    if start.exists():
        txt = start.read_text(encoding="utf-8", errors="replace")
        if "8787" in txt:
            add("Launcher port 8787", "start.sh wires the Living Mind UI/server on port 8787.", "start.sh")
        if "python" in txt.lower():
            add("Launcher runtime", "start.sh is the local launcher script for starting Living Mind services.", "start.sh")

    return facts

def _angles_for_symbol(inv: dict[str, Any]) -> list[tuple[str, str, str]]:
    name = inv["subject"]
    kind = inv["kind"]
    file = inv["file"]
    line = inv["line"]
    sig = inv["signature"] or name
    doc = inv.get("docstring") or ""
    resp = inv.get("responsibility") or _module_responsibility(file)
    role = doc if doc else f"{kind} declared as `{sig}`."
    return [
        ("forward_owner",
         f"Map lookup: the {kind} `{name}` belongs to which source file in this repository?",
         f"`{name}` is a {kind} defined in `{file}`."),
        ("reverse_signature",
         f"Reverse map: what is the declared signature of {kind} `{name}` in `{file}`?",
         f"{sig} (defined in {file}:{line})."),
        ("owner_module",
         f"Ownership: which module is responsible for providing `{name}` ({kind}) in Living Mind?",
         f"`{file}` owns `{name}`. Module responsibility: {resp}."),
        ("lookup_line",
         f"Lookup guidance: to inspect `{name}`, which file and line should be opened?",
         f"Open `{file}` at line {line} for `{name}` ({kind})."),
        ("failure_mode",
         f"Failure mode: callers break when `{name}` drifts; which defining file must be checked first?",
         f"Check `{file}` first; it defines `{name}` ({kind}) at line {line}."),
        ("why_not",
         f"Why-not: why would `{name}` not be found in an unrelated module? Give its canonical definition location.",
         f"`{name}` is canonically defined in `{file}` (line {line}); other modules may only import or reference it."),
        ("role",
         f"Role card: summarize the role of {kind} `{name}` as declared in `{file}`.",
         f"{role} (Signature: {sig}; location: {file}:{line})."),
        ("contract",
         f"Contract card: state the defining contract/location for `{name}`.",
         f"{kind} `{name}` is declared as `{sig}` in `{file}` at line {line}."),
    ]


def _angles_for_curated(inv: dict[str, Any]) -> list[tuple[str, str, str]]:
    subj = inv["subject"]
    fact = inv.get("curated_fact") or inv.get("docstring") or inv["signature"]
    file = inv["file"]
    return [
        ("forward",
         f"Architecture fact: what is the Living Mind rule for '{subj}'?",
         fact),
        ("inverse",
         f"Which architectural invariant is described by this statement: '{fact}'?",
         f"{subj} (source: {file})."),
        ("owner",
         f"Where in the codebase is the '{subj}' invariant grounded?",
         f"In `{file}`. Fact: {fact}"),
        ("caller",
         f"When working on '{subj}', which source file should an agent inspect first?",
         f"Inspect `{file}` first. Grounded fact: {fact}"),
        ("failure_mode",
         f"Failure mode: if '{subj}' is violated, what is the expected/grounded behavior or rule?",
         fact),
        ("why_not",
         f"Why does Living Mind enforce '{subj}'? State the grounded rule.",
         fact),
        ("verification",
         f"Verification cue: how can you confirm '{subj}' from source?",
         f"Check `{file}` for: {fact}"),
        ("contract",
         f"Contract card for '{subj}': give the invariant and its source module.",
         f"{fact} (Source: {file})."),
    ]


def expand_invariants_to_cards(invariants: list[dict[str, Any]]) -> list[dict[str, str]]:
    cards: list[dict[str, str]] = []
    for inv in invariants:
        if inv.get("curated_fact"):
            angles = _angles_for_curated(inv)
        else:
            angles = _angles_for_symbol(inv)
        for angle_name, prompt, completion in angles:
            cards.append({
                "prompt": _clean(prompt),
                "completion": _clean(completion),
                "category": f"{inv['kind']}:{angle_name}",
                "source_file": inv["file"],
                "subject": inv["subject"],
            })
    # stable dedupe by normalized prompt
    seen: set[str] = set()
    uniq: list[dict[str, str]] = []
    for c in cards:
        k = normalize_text(c["prompt"])
        if not k or k in seen:
            continue
        seen.add(k)
        uniq.append(c)
    return uniq

# ---------------------------------------------------------------------------
# Build / CLI
# ---------------------------------------------------------------------------

def build_arch_core(repo_root: Path) -> dict[str, Any]:
    symbols = collect_symbols(repo_root)
    # Build invariants from symbols (all collected symbols are architectural invariants)
    invariants: list[dict[str, Any]] = [symbol_to_invariant(s) for s in symbols]
    invariants.extend(curated_invariants(repo_root))

    # Deduplicate invariants by (file, subject, kind, signature)
    seen_inv: set[tuple[str, str, str, str]] = set()
    uniq_invariants: list[dict[str, Any]] = []
    for inv in invariants:
        k = (inv["file"], inv["subject"], inv["kind"], inv["signature"])
        if k in seen_inv:
            continue
        seen_inv.add(k)
        uniq_invariants.append(inv)
    invariants = uniq_invariants

    cards = expand_invariants_to_cards(invariants)

    # Anti-leak against held-out bench
    bench_path = repo_root / _BENCH_REL
    questions = load_benchmark_questions(bench_path)
    leak_filter = AntiLeakFilter(questions)
    kept, filtered = leak_filter.filter_cards(cards)

    # Hard assertion: no overlap remains in final deck
    for card in kept:
        reason = leak_filter.leak_reason(card["prompt"], card["completion"])
        if reason:
            raise AssertionError(f"leak survived filtering: {reason} :: {card['prompt'][:160]}")

    # Also assert we actually loaded questions (otherwise leak check is meaningless)
    if not questions:
        raise AssertionError(f"no benchmark questions loaded from {bench_path}")

    # Enforce 0 overlap against held-out benchmark (verified by assertion).
    assert filtered == 0, f"AntiLeakFilter found {filtered} overlapping cards against {bench_path}"

    # Keep within a focused range; if too many, prefer living_mind/ + curated + start.sh, then tools.
    # Target ~2000-2800 focused cards (rank-24 LoRA friendly).
    if len(kept) > 2800:
        primary = [c for c in kept if c["source_file"].startswith("living_mind/") or c["source_file"] == "start.sh" or c["category"].startswith("arch_invariant")]
        secondary = [c for c in kept if c not in primary]
        kept = primary + secondary[: max(0, 2800 - len(primary))]

    return {
        "repo_root": str(repo_root),
        "symbols_count": len(symbols),
        "invariants_count": len(invariants),
        "cards": kept,
        "filtered_leaks": filtered,
        "benchmark_questions": len(questions),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Living Mind arch-core study deck + FTS5 symbol index.")
    p.add_argument("--repo-root", default=str(REPO_ROOT), help="Repository root to inspect")
    p.add_argument("--out-deck", default="benchmarks/living_mind_arch_core_deck.jsonl", help="Output deck JSONL path")
    p.add_argument("--out-index", default="/tmp/lm_symbol_index.sqlite", help="Output SQLite FTS5 symbol index path")
    p.add_argument("--dry-run", action="store_true", help="Build and report without writing files")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    result = build_arch_core(repo_root)
    symbols = collect_symbols(repo_root)

    report = {
        "repo_root": str(repo_root),
        "symbols_indexed": len(symbols),
        "invariants": result["invariants_count"],
        "deck_cards": len(result["cards"]),
        "filtered_leaks": result["filtered_leaks"],
        "benchmark_questions": result["benchmark_questions"],
        "categories": dict(Counter(c["category"].split(":")[0] for c in result["cards"]).most_common()),
    }

    if len(result["cards"]) < 1500:
        raise SystemExit(f"FAIL: only {len(result['cards'])} cards (<1500)")
    if result["filtered_leaks"] != 0:
        # We still pass if leaks were filtered, but the brief asks to enforce 0 overlap verified by assertion.
        # The real invariant is: no overlap remains. We already asserted that. But keep this visible.
        print(f"WARNING: filtered {result['filtered_leaks']} leaking cards (none remain in output)")

    if args.dry_run:
        print(json.dumps(report, indent=2))
        print("DRY RUN OK")
        return

    out_deck = Path(args.out_deck)
    out_index = Path(args.out_index)
    out_deck.parent.mkdir(parents=True, exist_ok=True)
    out_index.parent.mkdir(parents=True, exist_ok=True)

    with out_deck.open("w", encoding="utf-8") as f:
        for card in result["cards"]:
            f.write(json.dumps(card, ensure_ascii=False) + "\n")

    build_symbol_index_db(symbols, out_index)

    print(json.dumps(report, indent=2))
    print(f"Wrote deck:  {out_deck}")
    print(f"Wrote index: {out_index}")


if __name__ == "__main__":
    main()
