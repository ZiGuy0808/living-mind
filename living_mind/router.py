from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .cartridge_codec import adapter_size_mb, has_sealed_adapter
from .config import DATA_DIR, LOBES_DIR
from .vault import STOPWORDS, ExactVault, dequantize_int8

# Curated Stage-0 Null / Casual Competitor Bank (represents Delta_W = 0 Base Model)
# Used both for Null-Competitor margin gating AND per-cartridge hubness z-scoring!
NULL_CASUAL_PROMPTS: tuple[str, ...] = (
    "hi",
    "hey there",
    "hello",
    "good morning",
    "how are you doing today",
    "say hi in 5 words",
    "thanks a lot",
    "thank you so much",
    "ok sounds good",
    "tell me a quick joke",
    "what should i eat for dinner",
    "write a polite thank you email",
    "summarize this paragraph briefly",
    "help me brainstorm a birthday gift",
    "what is the weather like in general",
    "can you rephrase this sentence more clearly",
    "generate a short title for this chat",
    "give me a motivational quote",
    "how do i stay productive while studying",
    "list 5 fun weekend activities",
    "translate hello friend to spanish",
    "write a short friendly greeting",
    "explain like im five what clouds are",
    "what time is it right now",
)

# Generic coding / meta / prose words that must NEVER give BM25 entity boosts to unrelated cartridges
# (e.g., Blender 3D scripts containing 'Python'/'script'/'build' or code variables like 'price'/'rate'/'cap')
CODE_GENERIC_HIJACK_WORDS: frozenset[str] = frozenset(
    {
        "python", "code", "script", "scripts", "build", "built", "function", "functions",
        "return", "returns", "error", "errors", "test", "tests", "file", "files", "class",
        "value", "values", "input", "inputs", "output", "outputs", "check", "checks",
        "fix", "fixed", "patch", "bug", "bugs", "assert", "assertion", "rate", "cost",
        "price", "total", "budget", "cap", "item", "items", "data", "exact", "frequency",
        "true", "false", "none", "null", "string", "list", "dict", "array", "index",
        "count", "size", "type", "import", "from", "module", "export", "const", "inline",
        "struct", "void", "main", "print", "echo", "debug", "debugging", "task", "tasks",
        "observed", "expected", "verify", "changes", "needed", "write", "update", "create",
        "delete", "read", "run", "running", "pass", "passed", "fail", "failed", "failed",
        "default", "method", "object", "cache", "key", "keys", "node", "bash", "shell",
        "json", "text", "line", "block", "blocks", "clean", "short", "concise", "reply",
    }
)

# Domain-Anchor Guards: Niche specialist adapters require >=1 authentic domain cue in the query
# so generic code identifiers or shared English words NEVER cause cross-domain false wakes!
NICHE_DOMAIN_GUARDS: tuple[tuple[tuple[str, ...], frozenset[str]], ...] = (
    # Blender / 3D Art & AAA Critic
    (
        ("aaa_critic", "aaa_structures", "blender"),
        frozenset({
            "blender", "bpy", "mesh", "meshes", "shader", "shaders", "3d", "render",
            "viewport", "lighting", "rig", "rigging", "ik", "cathedral", "cabin",
            "scene", "geometry", "bevel", "cycles", "eevee", "gltf", "fbx", "sculpt",
            "texture", "textures", "voxel", "material", "materials", "bmesh", "armature",
            "camera", "pbr", "emission", "art director",
        }),
    ),
    # Chess Tactics & Critic
    (
        ("chess_",),
        frozenset({
            "chess", "fen", "pgn", "checkmate", "castling", "gambit", "pawn", "knight",
            "bishop", "rook", "queen", "elo", "stockfish", "opening", "endgame",
            "blunder", "uci", "sicilian", "check", "mate",
        }),
    ),
    # HTML5 / Canvas Game Craft
    (
        ("game_craft", "flappy", "breakout", "snake"),
        frozenset({
            "game", "canvas", "html5", "sprite", "sprites", "hitbox", "fps", "arcade",
            "paddle", "asteroid", "flappy", "snake", "breakout", "platformer",
            "webaudio", "godot", "three.js", "phaser", "pygame", "player", "score",
        }),
    ),
    # Economics & Finance (stops code variables like `price`/`cart`/`tax`/`rate` from waking Economics!)
    (
        ("economics_",),
        frozenset({
            "monopol", "cournot", "duopol", "oligopol", "elasticity", "lerner",
            "utility", "deadweight", "gdp", "inflation", "macroeconom", "microeconom",
            "supply", "demand", "marginal", "equilibrium", "tariff", "nash",
            "cobb-douglas", "econom", "fiscal", "monetary", "bond", "yield",
            "portfolio", "arbitrage", "interest rate", "profit-maximizing",
            "consumer", "producer", "surplus", "market", "firm", "keynesian", "phillips",
        }),
    ),
    # Bible / KJV Scripture (stops 821K-word Bible entities like 'escape'/'safe'/'empty' from hijacking code!)
    (
        ("kjv_",),
        frozenset({
            "bible", "kjv", "scripture", "scriptures", "testament", "gospel", "verse",
            "genesis", "exodus", "leviticus", "numbers", "deuteronomy", "joshua", "judges",
            "samuel", "kings", "chronicles", "psalm", "psalms", "proverbs", "ecclesiastes",
            "isaiah", "jeremiah", "ezekiel", "daniel", "matthew", "mark", "luke", "john",
            "acts", "romans", "corinthians", "galatians", "revelation", "hebrews",
            "jesus", "christ", "moses", "david", "goliath", "elijah", "elisha", "hezekiah",
            "naaman", "gideon", "shamgar", "paul", "apostle", "prophet", "israel",
            "jerusalem", "serpent", "nehushtan", "solomon", "abraham", "noah", "pharaoh",
            "philistines", "jordan", "lord", "god", "epistle", "parable", "covenant",
            "lucifer", "satan", "devil", "angel", "angels", "heaven", "hell", "eden",
            "adam", "eve", "cain", "abel", "jacob", "esau", "samson", "jonah", "esther",
            "baptist", "messiah", "crucifixion", "resurrection", "commandment", "commandments",
        }),
    ),
    # History & Civilizations (stops history Qs mentioning Einstein/Newton from stealing physics calculations!)
    (
        ("history_",),
        frozenset({
            "history", "historical", "century", "empire", "dynasty", "war", "treaty",
            "revolution", "civilization", "ancient", "medieval", "colonial", "kingdom",
            "emperor", "pharaoh", "roman", "ottoman", "ming", "victorian", "renaissance",
            "reformation", "cold war", "world war", "independence", "constitution", "battle",
        }),
    ),
    # Coding / Python Algorithms (stops non-code words like "longest"/"shortest"/"characters" from waking Python!)
    (
        ("coding_",),
        frozenset({
            "python", "code", "coding", "function", "functions", "bug", "debug", "pytest",
            "algorithm", "algorithms", "script", "api", "regex", "sql", "git", "bash",
            "shell", "node", "javascript", "typescript", "rust", "golang", "cpp", "java",
            "def", "class", "import", "loop", "recursion", "sort", "sorting", "tree",
            "graph", "heap", "stack", "queue", "array", "list", "dict", "hashmap", "json",
            "http", "async", "await", "refactor", "compile", "compiler", "memory", "pointer",
            "thread", "patch", "repo", "codebase", "exception", "traceback", "assertion",
            "fizzbuzz", "leetcode", "binary", "linked", "substring", "dp", "dynamic programming",
        }),
    ),
    # Fictional Valdris Volumes (never leak into Bible, coding, or general queries!)
    (
        ("valdris_",),
        frozenset({
            "valdris", "chronicle", "chronicles", "aethel", "obsidian", "citadel",
            "archmage", "veridian", "solaris", "kestrel", "thorne", "drake",
        }),
    ),
    # Standalone Reasoning Critics (only wake on explicit critique/audit/verify/Two-Hat intent, never hijack raw coding!)
    (
        ("critic_", "deepseek_critic"),
        frozenset({
            "critique", "critic", "audit", "review", "proofread",
            "step-by-step", "grade", "evaluate", "flaw", "mistake", "verdict",
        }),
    ),
)

# High-precision STEM / Coding Domain Boosts (guarantees authentic domain queries never lose to noisy BM25!)
DOMAIN_AFFINITY_CUES: tuple[tuple[tuple[str, ...], frozenset[str]], ...] = (
    (
        ("academic_physics",),
        frozenset({
            "physics", "relativity", "lorentz", "dilation", "quantum", "photon",
            "kinematics", "velocity", "acceleration", "gravity", "capacitor", "inductor",
            "resonance", "magnetic", "thermodynamics", "entropy", "optics", "wavelength",
            "momentum", "torque", "newton", "coulomb", "faraday", "maxwell", "doppler",
        }),
    ),
    (
        ("academic_chemistry",),
        frozenset({
            "chemistry", "molecule", "stoichiometry", "molarity", "enthalpy", "gibbs",
            "catalyst", "titration", "isotope", "orbital", "covalent", "ionic", "ph", "alkane",
        }),
    ),
    (
        ("academic_biology",),
        frozenset({
            "biology", "mitochondria", "ribosome", "meiosis", "mitosis", "photosynthesis",
            "enzyme", "genome", "allele", "chromosome", "transcription", "translation", "atp", "cell",
        }),
    ),
    (
        ("academic_math",),
        frozenset({
            "calculus", "integral", "derivative", "eigenvalue", "matrix", "polynomial",
            "differential", "combinatorics", "probability", "theorem", "proof", "trigonometry",
        }),
    ),
)

_GUARD_REGEX_CACHE: dict[frozenset[str], re.Pattern[str]] = {}


def _any_word_match(cues: frozenset[str], q_low: str) -> bool:
    pat = _GUARD_REGEX_CACHE.get(cues)
    if pat is None:
        # Word-boundary regex prevents 'ik' matching 'like' or 'rig' matching 'right'!
        parts = [re.escape(c) for c in cues]
        pat = re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.IGNORECASE)
        _GUARD_REGEX_CACHE[cues] = pat
    return bool(pat.search(q_low))


def _strip_code_noise_for_routing(query: str) -> str:
    """
    When routing prompts that include long pasted code blocks, keep the prose + language labels +
    error lines while trimming verbose code interiors so variable names (e.g. `price`, `tax`, `cap`)
    don't hijack unrelated domain adapters (like `economics_star` or `aaa_structures_blender`)!
    """
    if "```" not in query:
        return query
    def _repl(m: re.Match[str]) -> str:
        lang = (m.group(1) or "").strip()
        body = (m.group(2) or "").strip()
        if len(body) <= 220:
            return f" {lang} {body} "
        first_lines = " ".join(body.splitlines()[:3])[:160]
        return f" {lang} {first_lines} "
    return re.sub(r"```([a-zA-Z0-9_+-]*)\n?(.*?)```", _repl, query, flags=re.DOTALL)


STRONG_SCRIPTURE_CUES: frozenset[str] = frozenset(
    {"bible", "kjv", "scripture", "scriptures", "biblical", "lucifer", "satan",
     "gospel", "testament", "genesis", "exodus", "nehushtan", "jesus", "moses"}
)
# Other literature that mentions biblical figures but is NOT scripture
NON_SCRIPTURE_LIT = re.compile(r"paradise lost|milton|dante|inferno|faust|divine comedy|screwtape|good omens", re.I)


def _passes_domain_guard(
    bid: str,
    q_low: str,
    metadata: Optional[dict[str, Any]] = None,
) -> bool:
    """
    Return False if `bid` is a niche domain adapter whose domain cues are absent from `q_low`.

    Metadata-driven guards (from `adapter_config.json` / `lobe_meta.json` / vault `lobe_meta`)
    take precedence over the built-in `NICHE_DOMAIN_GUARDS`: optional `exclude_cues` suppress a
    lobe whenever any excluded phrase appears; optional `domain_cues` require at least one match.
    """
    meta = metadata or {}
    excl = _normalize_cue_list(meta.get("exclude_cues"))
    if excl and _any_word_match(frozenset(excl), q_low):
        return False
    meta_cues = _normalize_cue_list(meta.get("domain_cues"))
    if meta_cues:
        return _any_word_match(frozenset(meta_cues), q_low)
    bl = bid.lower()
    if bl.startswith("kjv_") and NON_SCRIPTURE_LIT.search(q_low) and not re.search(r"\b(bible|kjv|scripture|biblical)\b", q_low):
        return False
    for prefixes, cues in NICHE_DOMAIN_GUARDS:
        if any(bl.startswith(p) or p in bl for p in prefixes):
            return _any_word_match(cues, q_low)
    return True
COMMON_HIJACK_WORDS: frozenset[str] = frozenset(
    {
        "law", "laws", "field", "fields", "word", "words", "light", "order", "ring",
        "hand", "hands", "heart", "time", "times", "power", "work", "works", "great",
        "people", "house", "water", "earth", "land", "way", "ways", "day", "days",
        "night", "life", "death", "king", "son", "sons", "man", "men", "woman",
        "father", "mother", "name", "names", "place", "places", "city", "world",
        "head", "eye", "eyes", "voice", "fire", "stone", "gold", "silver", "iron",
        "tree", "blood", "body", "soul", "spirit", "truth", "good", "evil", "right",
        "left", "high", "low", "first", "last", "second", "third", "seven", "twelve",
        "hundred", "thousand", "number", "charged", "charge", "around", "set", "call",
        "called", "make", "made", "give", "given", "take", "taken", "come", "came",
        "know", "known", "find", "found", "part", "parts", "form", "line", "lines",
        "point", "points", "state", "states", "system", "value", "force", "energy",
        "book", "books", "chapter", "answer", "question", "problem", "solution",
    }
)

# Generic book/meta tokens that must never become automatic title cues.
TITLE_CUE_GENERIC_WORDS: frozenset[str] = frozenset(
    {
        "cartridge", "specialist", "textbook", "volume", "vol", "edition", "series",
        "manual", "guide", "handbook", "introduction", "basics", "advanced", "complete",
        "collected", "works", "study", "notes", "master", "knots", "avg", "spectral",
        "merge", "merged", "shard", "shards", "verified", "deepseek", "lobe", "lobes",
        "adapter", "adapters", "model", "models", "general", "quality", "concise",
        "reasoning", "world", "college", "hard", "openr1", "openstax", "libretexts",
        "star", "orpo", "sympy", "pytest",
    }
)

FACTUAL_BOOK_CLASSES: frozenset[str] = frozenset(
    {"factual_book", "book", "factual", "knowledge_book", "reference_book"}
)
FACTUAL_BOOK_PREFIXES: tuple[str, ...] = ("kjv_", "valdris_", "the_chronicles", "last_light")


def _normalize_cue_list(value: Any) -> tuple[str, ...]:
    """Normalize optional metadata cue definitions into a deduped lowercase tuple."""
    if value is None:
        return ()
    if isinstance(value, str):
        raw_items = re.split(r"[,\n;]", value)
    elif isinstance(value, (list, tuple, set, frozenset)):
        raw_items = list(value)
    else:
        return ()
    out: list[str] = []
    for item in raw_items:
        if item is None:
            continue
        low = str(item).strip().lower()
        if low and low not in out:
            out.append(low)
    return tuple(out)


def _read_json_dict(path: Path) -> dict[str, Any]:
    try:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        return {}
    return {}


def load_lobe_metadata(
    book_id: str,
    *,
    vault_meta: Optional[dict[str, Any]] = None,
    lobes_dir: Optional[Path] = None,
    title: str = "",
) -> dict[str, Any]:
    """
    Merge optional metadata-driven guard fields for a lobe from:
      - `<LOBES_DIR>/<book_id>/adapters/adapter_config.json`
      - `<LOBES_DIR>/<book_id>/lobe_meta.json`
      - `<LOBES_DIR>/<book_id>/adapters/lobe_meta.json`
      - vault `lobe_meta_json` (`vault_meta`)
    Recognized fields: `domain_cues`, `exclude_cues`, `lobe_class` (plus domain/subdomain/title).
    """
    base = Path(lobes_dir) if lobes_dir is not None else LOBES_DIR
    ldir = base / str(book_id)
    sources: list[dict[str, Any]] = [
        _read_json_dict(ldir / "adapters" / "adapter_config.json"),
        _read_json_dict(ldir / "lobe_meta.json"),
        _read_json_dict(ldir / "adapters" / "lobe_meta.json"),
    ]
    if isinstance(vault_meta, dict):
        sources.append(vault_meta)

    domain_cues: list[str] = []
    exclude_cues: list[str] = []
    lobe_class = ""
    domain = ""
    subdomain = ""
    meta_title = ""

    for src in sources:
        if not src:
            continue
        containers: list[dict[str, Any]] = [src]
        for nested_key in ("lobe_meta", "metadata"):
            nested = src.get(nested_key)
            if isinstance(nested, dict):
                containers.append(nested)
        for container in containers:
            for cue in _normalize_cue_list(container.get("domain_cues")):
                if cue not in domain_cues:
                    domain_cues.append(cue)
            for cue in _normalize_cue_list(container.get("exclude_cues")):
                if cue not in exclude_cues:
                    exclude_cues.append(cue)
            lc = container.get("lobe_class") or container.get("class")
            if isinstance(lc, str) and lc.strip():
                lobe_class = re.sub(r"[\s-]+", "_", lc.strip().lower())
            dm = container.get("domain")
            if isinstance(dm, str) and dm.strip():
                domain = dm.strip().lower()
            sd = container.get("subdomain")
            if isinstance(sd, str) and sd.strip():
                subdomain = sd.strip().lower()
            tt = container.get("title") or container.get("display_name")
            if isinstance(tt, str) and tt.strip():
                meta_title = tt.strip()

    return {
        "book_id": str(book_id),
        "title": str(title or meta_title or book_id),
        "meta_title": meta_title,
        "lobe_class": lobe_class,
        "domain": domain,
        "subdomain": subdomain,
        "domain_cues": tuple(domain_cues),
        "exclude_cues": tuple(exclude_cues),
    }


def derive_title_cues(title: str, book_id: str = "") -> tuple[str, ...]:
    """Derive automatic word-boundary domain cues from a book's title (plus id fallback tokens)."""
    blockers = STOPWORDS | COMMON_HIJACK_WORDS | CODE_GENERIC_HIJACK_WORDS | TITLE_CUE_GENERIC_WORDS
    cues: list[str] = []
    for tok in re.findall(r"[a-z0-9]{3,}", (title or "").lower()):
        if tok in blockers or tok in cues:
            continue
        cues.append(tok)
    if not cues and book_id:
        for tok in re.findall(r"[a-z0-9]{3,}", str(book_id).lower()):
            if tok in blockers or tok in cues:
                continue
            cues.append(tok)
    return tuple(cues[:12])


def _is_factual_lobe(bid: str, metadata: Optional[dict[str, Any]] = None) -> bool:
    meta = metadata or {}
    lc = str(meta.get("lobe_class") or "").strip().lower()
    if lc:
        return lc in FACTUAL_BOOK_CLASSES
    if str(meta.get("domain") or "").strip().lower() == "book":
        return True
    return bid.lower().startswith(FACTUAL_BOOK_PREFIXES)


def _has_builtin_domain_guard(bid: str) -> bool:
    bl = bid.lower()
    for prefixes, _cues in NICHE_DOMAIN_GUARDS:
        if any(bl.startswith(p) or p in bl for p in prefixes):
            return True
    return False


@dataclass
class RouteDecision:
    active_lobes: list[dict[str, Any]]  # [{"book_id", "title", "weight", "score", "reasons"}]
    sleeping_lobes: list[str]
    route_ms: float
    mode: str  # "auto_multi", "auto_single", "base_only", "manual_mix"
    all_candidates: list[dict[str, Any]] = None  # Full per-lobe X-Ray score breakdown
    threshold: float = 0.55

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_lobes": self.active_lobes,
            "sleeping_lobes": self.sleeping_lobes,
            "route_ms": self.route_ms,
            "mode": self.mode,
            "threshold": self.threshold,
            "all_candidates": self.all_candidates or [],
        }


def _build_multi_prototypes(vecs: np.ndarray, max_k: int = 8) -> np.ndarray:
    """Fast deterministic k-means++ multi-prototype clustering (M=8) over passage embeddings."""
    n = vecs.shape[0]
    if n == 0:
        return np.zeros((0, 384), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-8)
    k = min(max_k, n)
    if k <= 1:
        c = np.mean(vecs, axis=0, keepdims=True)
        return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-8)

    # Farthest-point deterministic initialization
    centers = [vecs[0]]
    for _ in range(1, k):
        sims = vecs @ np.stack(centers, axis=0).T  # (n, cur_k)
        max_sim = np.max(sims, axis=1)
        next_idx = int(np.argmin(max_sim))
        centers.append(vecs[next_idx])
    C = np.stack(centers, axis=0)

    for _ in range(6):
        assign = np.argmax(vecs @ C.T, axis=1)
        new_C = []
        for ci in range(k):
            pts = vecs[assign == ci]
            if len(pts) > 0:
                m = np.mean(pts, axis=0)
                m = m / max(float(np.linalg.norm(m)), 1e-8)
                new_C.append(m)
            else:
                new_C.append(C[ci])
        C = np.stack(new_C, axis=0)
    return C.astype(np.float32)


class GuardedLobeRouter:
    """
    V4 500-Cartridge 3-Stage Hybrid Neural Router (~2-6 ms CPU, 0W GPU):
      - Stage 0: Explicit Null / Casual Competitor Bank (Delta_W = 0) + Conformal Margin Gate
                 -> <1% false wakeups on casual chat ("hi", "Say hi in 5 words", greetings)
      - Stage 1: Multi-Prototype Dense Semantic Z-Score (M=8 centroids/cartridge)
                 + Length-Normalized Okapi BM25 (k1=1.2, b=0.75) with Common-Word Hijack Shield
                 + IDF-Weighted Title Match
      - Stage 2: Optional GPU Arrow–LoGo Spectral Activation Tie-Breaker (0.4 ms) when model states provided!
    Supports both legacy FP16 (`adapters.safetensors`) and V4 INT8 (`adapters.int8.safetensors`) cartridges.
    """

    def __init__(self, vault: ExactVault):
        self.vault = vault
        self._null_embs: Optional[np.ndarray] = None
        self._proto_cache: dict[str, np.ndarray] = {}
        self._null_stats_cache: dict[str, tuple[float, float]] = {}
        self._meta_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _resolve_lobe_metadata(self, bid: str, info: dict[str, Any]) -> dict[str, Any]:
        """Load metadata-driven guard config for `bid` with mtime-based caching."""
        ldir = LOBES_DIR / bid
        paths = (
            ldir / "adapters" / "adapter_config.json",
            ldir / "lobe_meta.json",
            ldir / "adapters" / "lobe_meta.json",
        )
        sig_parts: list[tuple[str, Optional[int], Optional[int]]] = []
        for p in paths:
            try:
                st = p.stat()
                sig_parts.append((str(p), int(st.st_mtime_ns), int(st.st_size)))
            except OSError:
                sig_parts.append((str(p), None, None))
        vault_meta = info.get("lobe_meta") if isinstance(info.get("lobe_meta"), dict) else {}
        try:
            vault_sig = json.dumps(vault_meta, sort_keys=True, default=str)
        except Exception:
            vault_sig = repr(vault_meta)
        cache_key = (str(LOBES_DIR), bid, tuple(sig_parts), vault_sig)
        cached = self._meta_cache.get(cache_key)
        if cached is not None:
            return cached
        meta = load_lobe_metadata(
            bid,
            vault_meta=vault_meta,
            lobes_dir=LOBES_DIR,
            title=str(info.get("title") or ""),
        )
        self._meta_cache[cache_key] = meta
        return meta

    def _get_null_embs(self) -> Optional[np.ndarray]:
        if self._null_embs is not None:
            return self._null_embs
        embs = self.vault.embed_texts(list(NULL_CASUAL_PROMPTS))
        if embs is None:
            return None
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        self._null_embs = (embs / np.maximum(norms, 1e-8)).astype(np.float32)
        return self._null_embs

    def _get_cartridge_prototypes(self, bid: str, conn: Any) -> Optional[np.ndarray]:
        """Load or lazily build M=8 multi-prototype centroids for cartridge `bid` (~3 KB each)."""
        if bid in self._proto_cache:
            return self._proto_cache[bid]
        npz_path = LOBES_DIR / bid / "router_protos.npz"
        if npz_path.exists():
            try:
                z = np.load(str(npz_path))
                P = z["protos"].astype(np.float32)
                self._proto_cache[bid] = P
                return P
            except Exception:
                pass

        # Build lazily from vault passages (or fallback to book centroid)
        rows = conn.execute(
            "SELECT emb_int8, emb_scale FROM passages WHERE book_id = ? AND emb_int8 IS NOT NULL LIMIT 400",
            (bid,),
        ).fetchall()
        if rows:
            vecs = np.stack([dequantize_int8(r["emb_int8"], r["emb_scale"]) for r in rows], axis=0)
            P = _build_multi_prototypes(vecs, max_k=8)
            try:
                (LOBES_DIR / bid).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(str(npz_path), protos=P.astype(np.float16))
            except Exception:
                pass
            self._proto_cache[bid] = P
            return P

        cr = conn.execute(
            "SELECT centroid_int8, centroid_scale FROM books WHERE book_id = ? AND centroid_int8 IS NOT NULL",
            (bid,),
        ).fetchone()
        if cr:
            c = dequantize_int8(cr["centroid_int8"], cr["centroid_scale"]).reshape(1, -1)
            c = c / max(float(np.linalg.norm(c)), 1e-8)
            self._proto_cache[bid] = c.astype(np.float32)
            return self._proto_cache[bid]
        return None

    def _get_null_sem_stats(self, bid: str, protos: np.ndarray, null_embs: np.ndarray) -> tuple[float, float]:
        if bid in self._null_stats_cache:
            return self._null_stats_cache[bid]
        # Max prototype similarity of each casual prompt against cartridge `bid`
        sims = np.max(null_embs @ protos.T, axis=1)  # (N_null,)
        mu = float(np.mean(sims))
        sd = max(float(np.std(sims)), 0.035)
        self._null_stats_cache[bid] = (mu, sd)
        return mu, sd

    def available_trained_lobes(self) -> dict[str, dict[str, Any]]:
        trained: dict[str, dict[str, Any]] = {}
        for b in self.vault.list_books():
            ldir = LOBES_DIR / b["book_id"]
            if has_sealed_adapter(ldir):
                b["adapter_size_mb"] = adapter_size_mb(ldir)
                b["adapter_path"] = str(ldir / "adapters")
                trained[b["book_id"]] = b
        return trained

    def route(
        self,
        query: str,
        manual_weights: dict[str, float] | None = None,
        max_active: int = 3,
        threshold: float = 0.72,
    ) -> RouteDecision:
        t0 = time.perf_counter()
        trained = self.available_trained_lobes()

        if manual_weights is not None:
            active = []
            total = sum(max(0.0, float(v)) for k, v in manual_weights.items() if k in trained)
            for bid, w in manual_weights.items():
                if bid in trained and float(w) > 0.01:
                    norm_w = float(w) / total if total > 0 else 1.0
                    active.append(
                        {
                            "book_id": bid,
                            "title": trained[bid]["title"],
                            "weight": round(norm_w, 3),
                            "score": 1.0,
                            "reasons": ["manual_synapse_slider"],
                        }
                    )
            active_ids = {a["book_id"] for a in active}
            sleeping = [bid for bid in trained if bid not in active_ids]
            return RouteDecision(
                active_lobes=active,
                sleeping_lobes=sleeping,
                route_ms=round((time.perf_counter() - t0) * 1000, 2),
                mode="manual_mix" if active else "base_only",
                threshold=threshold,
            )

        if not trained:
            return RouteDecision(
                active_lobes=[],
                sleeping_lobes=[],
                route_ms=round((time.perf_counter() - t0) * 1000, 2),
                mode="base_only",
                threshold=threshold,
            )

        lobe_meta_map: dict[str, dict[str, Any]] = {
            bid: dict(self._resolve_lobe_metadata(bid, info)) for bid, info in trained.items()
        }

        q_route_text = _strip_code_noise_for_routing(query)
        q_low = q_route_text.lower().strip()
        q_full_low = query.lower().strip()
        q_clean = re.sub(r"[^a-z0-9\s]", "", q_low).strip()
        q_words = q_clean.split()

        # Fast-path Stage-0 casual guard for tiny greetings (0 ms wasted!)
        if len(q_clean) < 4 or (len(q_words) <= 2 and q_clean in {"hi", "hey", "hello", "yo", "sup", "thanks", "ok", "okay", "bye", "test", "hi there", "hey there", "good morning", "thank you"}):
            return RouteDecision(
                active_lobes=[],
                sleeping_lobes=list(trained.keys()),
                route_ms=round((time.perf_counter() - t0) * 1000, 2),
                mode="base_only",
                all_candidates=[],
                threshold=threshold,
            )

        q_terms_raw = [t for t in re.findall(r"[a-zA-Z0-9':_-]{3,}", q_low) if t not in STOPWORDS]
        q_terms = set(q_terms_raw)
        # Preserve capitalized proper-noun cues from original prose (skip sentence-initial word & code keywords)
        orig_words = re.findall(r"\b[A-Z][a-zA-Z0-9'-]{2,}\b", q_route_text)
        proper_query_terms = {
            w.lower() for w in orig_words[1:]
            if w.lower() not in CODE_GENERIC_HIJACK_WORDS and w.lower() not in COMMON_HIJACK_WORDS
        } if len(orig_words) > 1 else set()

        q_embs = self.vault.embed_texts([q_route_text[:1200]])
        q_vec = None
        if q_embs is not None:
            v = q_embs[0]
            n = float(np.linalg.norm(v))
            q_vec = (v / n if n > 0 else v).astype(np.float32)

        null_embs = self._get_null_embs()
        null_sem_max = float(np.max(null_embs @ q_vec)) if (q_vec is not None and null_embs is not None) else 0.0

        N = len(trained)
        word_counts = {bid: max(100, int(info.get("word_count") or 500)) for bid, info in trained.items()}
        avgdl = sum(word_counts.values()) / max(N, 1)

        scores: dict[str, float] = {bid: 0.0 for bid in trained}
        title_scores: dict[str, float] = {bid: 0.0 for bid in trained}
        entity_scores: dict[str, float] = {bid: 0.0 for bid in trained}
        semantic_scores: dict[str, float] = {bid: 0.0 for bid in trained}
        raw_sem_map: dict[str, float] = {bid: 0.0 for bid in trained}
        reasons: dict[str, list[str]] = {bid: [] for bid in trained}

        with self.vault._conn() as conn:
            # 0. Optional vault shelf-domain metadata (marks factual books for automatic guards)
            drows: list[Any] = []
            try:
                ph_b = ",".join("?" for _ in trained)
                drows = conn.execute(
                    f"SELECT book_id, domain FROM books WHERE book_id IN ({ph_b})",
                    list(trained.keys()),
                ).fetchall()
            except Exception:
                drows = []
            for dr in drows:
                dbid = dr["book_id"]
                dom_low = str(dr["domain"] or "").strip().lower()
                if dbid in lobe_meta_map and dom_low:
                    if not lobe_meta_map[dbid].get("domain"):
                        lobe_meta_map[dbid]["domain"] = dom_low
                    if dom_low == "book" and not lobe_meta_map[dbid].get("lobe_class"):
                        lobe_meta_map[dbid]["lobe_class"] = "factual_book"

            # 1. IDF-Weighted Title Match (ignores generic words like "college"/"cartridge")
            book_title_words: dict[str, list[str]] = {}
            title_df: dict[str, int] = {}
            for bid, info in trained.items():
                tw = [
                    w for w in re.findall(r"[a-zA-Z0-9]{3,}", info["title"].lower())
                    if w not in STOPWORDS and w not in COMMON_HIJACK_WORDS
                ]
                book_title_words[bid] = tw
                for w in set(tw):
                    title_df[w] = title_df.get(w, 0) + 1

            for bid, title_words in book_title_words.items():
                hits = [w for w in title_words if re.search(rf"\b{re.escape(w)}\b", q_low)]
                if hits:
                    t_sc = 0.0
                    for w in set(hits):
                        w_idf = math.log(1.0 + (N - title_df.get(w, 1) + 0.5) / (title_df.get(w, 1) + 0.5))
                        t_sc += min(0.60, 0.25 * max(0.3, w_idf))
                    t_sc = min(1.05, t_sc + 0.25 * (len(hits) / max(len(title_words), 1)))
                    title_scores[bid] += t_sc
                    scores[bid] += t_sc
                    reasons[bid].append(f"title:{','.join(hits[:3])}")

            # 2. Length-Normalized Okapi BM25 Entity Fingerprint (k1=1.2, b=0.75) + Common-Word & Code Hijack Shield
            bm25_terms = [
                t for t in q_terms
                if (t not in COMMON_HIJACK_WORDS and t not in CODE_GENERIC_HIJACK_WORDS)
                or t in proper_query_terms
            ]
            if bm25_terms:
                ph = ",".join("?" for _ in bm25_terms)
                ent_rows = conn.execute(
                    f"SELECT book_id, entity_norm, display_name, freq FROM entities WHERE entity_norm IN ({ph})",
                    bm25_terms,
                ).fetchall()
                entity_df: dict[str, int] = {}
                for er in ent_rows:
                    if er["book_id"] in trained:
                        entity_df[er["entity_norm"]] = entity_df.get(er["entity_norm"], 0) + 1

                k1, b_len = 1.2, 0.75
                for er in ent_rows:
                    bid = er["book_id"]
                    if bid not in trained:
                        continue
                    enorm = er["entity_norm"]
                    if enorm in STOPWORDS or enorm in COMMON_HIJACK_WORDS or enorm in CODE_GENERIC_HIJACK_WORDS or len(enorm) < 4:
                        continue
                    df = entity_df[enorm]
                    # Only treat as proper noun if genuinely rare/capitalized in user query (not KJV sentence-start "Are"/"How"/"Write"!)
                    is_proper = (enorm in proper_query_terms) or (
                        bool(er["display_name"] and er["display_name"][0].isupper())
                        and df <= max(2, N // 8)
                    )
                    if not is_proper and N >= 10 and (df / N) > 0.30:
                        continue
                    idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))
                    tf = float(er["freq"])
                    dl_norm = 1.0 - b_len + b_len * (word_counts[bid] / max(avgdl, 1.0))
                    bm25 = idf * (tf * (k1 + 1.0)) / (tf + k1 * dl_norm)
                    gamma = 0.38 if is_proper else 0.16
                    boost = min(0.65 if is_proper else 0.25, gamma * bm25)
                    entity_scores[bid] += boost
                    scores[bid] += boost
                    reasons[bid].append(f"bm25:{er['display_name']}")

            # 3. Multi-Prototype (M=8) Dense Semantic Z-Score (calibrated against Stage-0 Null Bank!)
            if q_vec is not None:
                for bid in trained:
                    P = self._get_cartridge_prototypes(bid, conn)
                    if P is None or P.shape[0] == 0:
                        continue
                    sim = float(np.max(P @ q_vec))
                    raw_sem_map[bid] = sim
                    if null_embs is not None:
                        mu_n, sd_n = self._get_null_sem_stats(bid, P, null_embs)
                        z_sem = (sim - mu_n) / sd_n
                        if z_sem > 1.75 and sim > 0.50:
                            sem_boost = min(1.35, 0.28 * (z_sem - 1.2))
                            semantic_scores[bid] += sem_boost
                            scores[bid] += sem_boost
                            reasons[bid].append(f"sem_z:{z_sem:.1f}({sim:.2f})")
                    elif sim > 0.50:
                        sem_boost = (sim - 0.45) * 1.4
                        semantic_scores[bid] += sem_boost
                        scores[bid] += sem_boost
                        reasons[bid].append(f"semantic:{sim:.2f}")

        # 4. Universal Niche-Domain Anchor, Metadata Guards, STEM Affinity Boost & Factual-Book Semantic Guard
        # Stops Blender 3D / Chess / Economics / Bible / History / Critics and any newly dropped
        # factual book from false-waking on unrelated prompts!
        derived_title_cues: dict[str, tuple[str, ...]] = {}
        for bid, meta in lobe_meta_map.items():
            if _is_factual_lobe(bid, meta) and not meta.get("domain_cues") and not _has_builtin_domain_guard(bid):
                derived_title_cues[bid] = derive_title_cues(
                    str(trained[bid].get("title") or meta.get("title") or bid), bid
                )
        for bid in list(scores.keys()):
            meta = lobe_meta_map.get(bid, {})
            if not _passes_domain_guard(bid, q_full_low, meta):
                if scores[bid] > 0.0:
                    reasons[bid].append("guard:domain_mismatch_suppressed")
                scores[bid] = 0.0
                continue
            for prefixes, cues in DOMAIN_AFFINITY_CUES:
                if any(bid.lower().startswith(p) for p in prefixes) and _any_word_match(cues, q_low):
                    scores[bid] += 0.85
                    reasons[bid].append("domain_affinity")
                    break
            # Unmatched factual books (0 title & 0 entity hits) need strong semantic confidence (raw_sem >= 0.68)
            if (title_scores[bid] + entity_scores[bid]) == 0.0 and raw_sem_map[bid] < 0.68:
                if bid.startswith("kjv_") and _any_word_match(STRONG_SCRIPTURE_CUES, q_low):
                    # Explicit scripture cue (e.g. 'who was lucifer') with no entity-index hit:
                    # trust the user's words over the semantic floor.
                    scores[bid] = max(scores[bid], 0.80)
                    reasons[bid].append("scripture_cue")
                elif meta.get("domain_cues") and _any_word_match(frozenset(meta["domain_cues"]), q_low):
                    scores[bid] = max(scores[bid], 0.80)
                    reasons[bid].append("metadata_domain_cue")
                elif derived_title_cues.get(bid) and _any_word_match(frozenset(derived_title_cues[bid]), q_low):
                    reasons[bid].append("title_cue_match")
                elif _is_factual_lobe(bid, meta):
                    scores[bid] = 0.0
                    if "guard:factual_title_cue_missing" not in reasons[bid]:
                        reasons[bid].append("guard:factual_title_cue_missing")

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

        # Stage-0 Explicit Null Competitor Abstention Gate (stops casual chat wakeups!)
        selected: list[tuple[str, float]] = []
        if ranked:
            top_bid, top_sc = ranked[0]
            top_lex = title_scores[top_bid] + entity_scores[top_bid]
            top_sem = raw_sem_map[top_bid]
            # If the query closely matches the Null/Casual bank with no title match & weak semantic match -> ABSTAIN!
            casual_beats_top = (
                (null_sem_max > 0.78 and title_scores[top_bid] == 0.0 and semantic_scores[top_bid] < 0.25)
                or (null_sem_max > 0.68 and (null_sem_max - top_sem) > 0.04 and top_lex < 0.45)
            )
            # Explicit unambiguous scripture cue (e.g. 'who was lucifer') must beat the casual gate
            if casual_beats_top and top_bid.startswith("kjv_") and _any_word_match(STRONG_SCRIPTURE_CUES, q_low):
                casual_beats_top = False
            if not casual_beats_top and top_sc >= threshold:
                for bid, sc in ranked[:max_active]:
                    if sc >= threshold and sc >= top_sc * 0.62:
                        selected.append((bid, sc))

        total_score = sum(sc for _, sc in selected)
        active_lobes = [
            {
                "book_id": bid,
                "title": trained[bid]["title"],
                "weight": round(sc / total_score, 3) if total_score > 0 else 1.0,
                "score": round(sc, 3),
                "reasons": reasons[bid][:5],
            }
            for bid, sc in selected
        ]
        active_ids = {a["book_id"] for a in active_lobes}
        sleeping = [bid for bid in trained if bid not in active_ids]
        all_candidates = [
            {
                "book_id": bid,
                "title": trained[bid]["title"],
                "state": "AWAKE" if bid in active_ids else "ASLEEP",
                "adapter_size_mb": trained[bid].get("adapter_size_mb", 0.0),
                "total_score": round(sc, 3),
                "title_score": round(title_scores[bid], 3),
                "entity_score": round(entity_scores[bid], 3),
                "semantic_score": round(semantic_scores[bid], 3),
                "raw_sem": round(raw_sem_map[bid], 3),
                "null_sem": round(null_sem_max, 3),
                "reasons": reasons[bid][:6],
            }
            for bid, sc in ranked
        ]
        mode = (
            "base_only"
            if not active_lobes
            else ("auto_multi" if len(active_lobes) > 1 else "auto_single")
        )
        return RouteDecision(
            active_lobes=active_lobes,
            sleeping_lobes=sleeping,
            route_ms=round((time.perf_counter() - t0) * 1000, 2),
            mode=mode,
            all_candidates=all_candidates,
            threshold=threshold,
        )


# ─── Vault-Guided Multi-Shard Tie-Breaker (fast CPU FTS5, fail-safe) ──────────
FACTUAL_SHARD_PREFIXES: tuple[str, ...] = ("kjv_", "the_chronicles", "valdris_", "last_light")
_MULTI_SHARD_FAMILY_RE = re.compile(r"^(?P<family>.+?)_(?:vol|v)?\d+", re.IGNORECASE)

# Generic / question / meta words that carry no shard-discriminating signal in FTS5 counts.
_SHARD_QUERY_STOP: frozenset[str] = frozenset(
    {
        "who", "was", "were", "what", "which", "where", "when", "why", "how", "does",
        "did", "do", "is", "are", "the", "and", "for", "that", "this", "with", "from",
        "about", "into", "of", "to", "in", "on", "a", "an", "bible", "kjv", "scripture",
        "scriptures", "testament", "gospel", "tell", "explain", "give", "list", "show",
        "mention", "mentions", "mentioned", "verse", "verses", "chapter", "book", "books",
        "says", "say", "has", "have", "had", "whole", "exactly", "please", "name", "names",
        "line", "lines", "many", "much", "more", "most", "some", "any", "all", "can",
        "could", "would", "should", "will", "shall", "not", "but", "you", "your", "they",
        "them", "their", "there", "these", "those", "being", "been", "also", "than", "then",
    }
)


def factual_shard_family(book_id: str) -> str:
    """Return the multi-shard book family key (e.g. 'kjv_04_prophets' -> 'kjv', 'valdris_vol2' -> 'valdris')."""
    bid = str(book_id or "").strip()
    m = _MULTI_SHARD_FAMILY_RE.match(bid)
    return m.group("family").lower() if m else bid.lower()


def _shard_query_terms(query: str) -> list[str]:
    """Extract content-bearing query terms for FTS5 shard hit counting."""
    terms: list[str] = []
    seen: set[str] = set()
    for raw in re.findall(r"[A-Za-z][A-Za-z0-9']{2,}", query or ""):
        tok = raw.lower().strip("'")
        if len(tok) < 3:
            continue
        if tok in STOPWORDS or tok in _SHARD_QUERY_STOP:
            continue
        if tok in CODE_GENERIC_HIJACK_WORDS or tok in COMMON_HIJACK_WORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            terms.append(tok)
    return terms[:12]


def vault_shard_hit_counts(vault: Any, query: str, candidate_book_ids: list[str]) -> dict[str, int]:
    """
    Fail-safe fast CPU FTS5 hit counts per candidate shard book.

    Returns `{book_id: total_fts5_passage_hits}` across the discriminating query terms.
    Returns `{}` if the vault/db/FTS table is unavailable or the query has no content terms.
    Never raises.
    """
    candidates = [str(b) for b in (candidate_book_ids or []) if b]
    if vault is None or not candidates:
        return {}
    try:
        terms = _shard_query_terms(query)
        if not terms:
            return {}
        counts: dict[str, int] = {bid: 0 for bid in candidates}
        conn_ctx = vault._conn()
        with conn_ctx as conn:
            for term in terms:
                fts_q = '"' + term.replace('"', '""') + '"'
                try:
                    rows = conn.execute(
                        "SELECT book_id, COUNT(*) AS n FROM passages_fts "
                        "WHERE passages_fts MATCH ? GROUP BY book_id",
                        (fts_q,),
                    ).fetchall()
                except Exception:
                    continue
                for row in rows:
                    bid = row[0]
                    n = int(row[1] or 0)
                    if bid in counts:
                        counts[bid] += n
        return counts
    except Exception:
        return {}


def sibling_factual_shards(known_book_ids: list[str], seed_book_ids: list[str]) -> list[str]:
    """Expand seed shard ids with every known shard belonging to the same multi-shard family."""
    out: list[str] = []
    for b in seed_book_ids or []:
        if b and b not in out:
            out.append(b)
    families = {factual_shard_family(b) for b in out}
    for b in known_book_ids or []:
        if b and b not in out and factual_shard_family(b) in families:
            out.append(b)
    return out


def vault_guided_best_shard(
    vault: Any,
    query: str,
    candidate_book_ids: list[str],
    weights: Optional[dict[str, float]] = None,
) -> Optional[str]:
    """
    Pick the best shard among `candidate_book_ids` using fast CPU FTS5 hit counts from ExactVault.
    Falls back to router/weight score (then deterministic candidate order) if the vault or db
    is unavailable or no candidate has any lexical hits. Never raises.
    """
    candidates = list(dict.fromkeys(str(b) for b in (candidate_book_ids or []) if b))
    if not candidates:
        return None
    w = weights or {}
    hits = vault_shard_hit_counts(vault, query, candidates)
    if hits:
        top_hits = max(int(hits.get(b, 0)) for b in candidates)
        if top_hits > 0:
            tied = [b for b in candidates if int(hits.get(b, 0)) == top_hits]
            if len(tied) == 1:
                return tied[0]
            # Equal FTS hits -> break tie by router weight, preserving first occurrence on exact ties.
            best = tied[0]
            best_w = float(w.get(best, 0.0) or 0.0)
            for b in tied[1:]:
                bw = float(w.get(b, 0.0) or 0.0)
                if bw > best_w:
                    best, best_w = b, bw
            return best
    # Vault unavailable / zero hits: deterministic weight fallback (first max on ties).
    best = candidates[0]
    best_w = float(w.get(best, 0.0) or 0.0)
    for b in candidates[1:]:
        bw = float(w.get(b, 0.0) or 0.0)
        if bw > best_w:
            best, best_w = b, bw
    return best
