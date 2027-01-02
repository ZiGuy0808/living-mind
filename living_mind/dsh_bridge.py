from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .branches import BRANCH_REGISTRY, DATA_FACTORY_DIR, get_branch_overview
from .cartridge_codec import adapter_weight_path, has_sealed_adapter
from .config import DATA_DIR, LOBES_DIR, ensure_dirs
from .daemon import EpisodicForgeQueue
from .execution_trace import choose_execution_mode, read_recent_traces
from .gpu_lease import OneModelGPULease
from .router import GuardedLobeRouter
from .vault import ExactVault, extract_text_from_file

ensure_dirs()

BRIDGE_STATE_PATH = DATA_DIR / "dsh_bridge_state.json"
DEFAULT_BRIDGE_STATE: dict[str, Any] = {
    "auto_memorize": True,
    "auto_sleep_study": True,
    "pinned_lobes": [],
    "disabled_lobes": [],
    "custom_names": {},
    "lobe_domains": {},
}

# Explicit & high-signal auto-memorize intent triggers (plain, zero false-positive spam)
EXPLICIT_MEMORIZE_RE = re.compile(
    r"\b(?:remember\s+this|memorize\s+this|never\s+forget|save\s+this\s+to\s+(?:living\s+mind|memory)|"
    r"study\s+this\s+(?:book|doc|file|text)|add\s+this\s+to\s+living\s+mind|learn\s+this\s+(?:book|file|permanently))\b",
    re.IGNORECASE,
)
BOOK_PATH_RE = re.compile(r"(/[^\s\"']+\.(?:txt|md|pdf))\b", re.IGNORECASE)


def _load_state() -> dict[str, Any]:
    if BRIDGE_STATE_PATH.exists():
        try:
            raw = json.loads(BRIDGE_STATE_PATH.read_text(encoding="utf-8"))
            return {**DEFAULT_BRIDGE_STATE, **raw}
        except Exception:
            pass
    return dict(DEFAULT_BRIDGE_STATE)


def _save_state(state: dict[str, Any]) -> None:
    BRIDGE_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = BRIDGE_STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(BRIDGE_STATE_PATH)


# CPU-ONLY FastAPI Bridge (NEVER imports mlx.core -> 0.0 GB GPU RAM, 0 conflict with Splash/Strata!)
app = FastAPI(title="Living Mind DSH CPU Bridge", version="3.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

vault = ExactVault()
WORLD_VAULT_PATH = DATA_DIR / "world_vault.db"
_world_vault: Optional[ExactVault] = ExactVault(db_path=WORLD_VAULT_PATH) if WORLD_VAULT_PATH.exists() else None


def _get_world_vault() -> Optional[ExactVault]:
    global _world_vault
    if _world_vault is None and WORLD_VAULT_PATH.exists():
        _world_vault = ExactVault(db_path=WORLD_VAULT_PATH)
    return _world_vault
router = GuardedLobeRouter(vault)
queue = EpisodicForgeQueue()
gpu_lease = OneModelGPULease()
_state_lock = threading.Lock()
_bridge_state = _load_state()
_bridge_state_mtime: float = BRIDGE_STATE_PATH.stat().st_mtime if BRIDGE_STATE_PATH.exists() else 0.0
_tool_events: deque[dict[str, Any]] = deque(maxlen=80)


def _refresh_state_if_changed() -> dict[str, Any]:
    """Reload dsh_bridge_state.json automatically if edited by another running process (Studio/Gateway/CLI)."""
    global _bridge_state, _bridge_state_mtime
    if BRIDGE_STATE_PATH.exists():
        try:
            mt = BRIDGE_STATE_PATH.stat().st_mtime
            if mt > _bridge_state_mtime:
                _bridge_state = _load_state()
                _bridge_state_mtime = mt
        except Exception:
            pass
    return _bridge_state
_worker_proc: Optional[subprocess.Popen] = None
_worker_lock = threading.Lock()


def _log_tool_event(
    tool: str,
    icon_kind: str,
    summary: str,
    *,
    ok: bool = True,
    ms: float = 0.0,
    lobes: Optional[list[str]] = None,
    detail: str = "",
) -> dict[str, Any]:
    ev = {
        "id": int(time.time() * 1000),
        "ts": round(time.time(), 2),
        "tool": tool,
        "iconKind": icon_kind,
        "summary": summary[:200],
        "detail": detail[:400],
        "ok": ok,
        "ms": round(ms, 1),
        "lobes": lobes or [],
    }
    _tool_events.appendleft(ev)
    return ev


def _infer_domain(lobe_id: str, custom_domains: dict[str, str]) -> str:
    if lobe_id in custom_domains:
        return custom_domains[lobe_id]
    low = lobe_id.lower()
    if low.startswith("academic_"):
        return "academic_college"
    if low.startswith(("kjv_", "valdris_", "the_chronicles", "last_light")):
        return "knowledge_engineering"
    if low.startswith(("aaa_", "game_craft", "deepseek_critic")):
        return "gaming_aaa"
    if low.startswith("chess_"):
        return "critical_thinking"
    for bid, meta in BRANCH_REGISTRY.items():
        if lobe_id in meta.get("lobes", []):
            return bid
    return "custom_memory"


def _discover_all_lobes() -> list[dict[str, Any]]:
    """Combine Vault books + ALL sealed safetensors adapters on disk into one unified catalog."""
    with _state_lock:
        pinned = set(_bridge_state.get("pinned_lobes", []))
        disabled = set(_bridge_state.get("disabled_lobes", []))
        custom_names = dict(_bridge_state.get("custom_names", {}))
        custom_domains = dict(_bridge_state.get("lobe_domains", {}))

    books_by_id = {b["book_id"]: b for b in vault.list_books()}
    disk_lobe_ids = set()
    if LOBES_DIR.exists():
        for d in sorted(LOBES_DIR.iterdir()):
            if has_sealed_adapter(d):
                disk_lobe_ids.add(d.name)

    all_ids = sorted(set(books_by_id.keys()) | disk_lobe_ids)
    out = []
    for lid in all_ids:
        b = books_by_id.get(lid)
        sfile = adapter_weight_path(LOBES_DIR / lid / "adapters")
        cfile = LOBES_DIR / lid / "adapters" / "adapter_config.json"
        sealed = sfile is not None and sfile.exists()
        size_mb = round(sfile.stat().st_size / (1024 * 1024), 2) if sealed else 0.0
        rank = None
        method = ""
        if cfile.exists():
            try:
                cfg = json.loads(cfile.read_text(encoding="utf-8"))
                rank = cfg.get("lora_parameters", {}).get("rank")
                method = str(cfg.get("training_method") or cfg.get("merge_method") or "disc_seal_rlvr")
            except Exception:
                pass
        default_title = b["title"] if b else lid.replace("_", " ").title()
        out.append(
            {
                "lobe_id": lid,
                "name": custom_names.get(lid, default_title),
                "default_title": default_title,
                "domain": _infer_domain(lid, custom_domains),
                "sealed": sealed,
                "status": "sealed" if sealed else (b["lobe_status"] if b else "vault_only"),
                "size_mb": size_mb,
                "rank": rank,
                "method": method,
                "pinned": lid in pinned,
                "enabled": lid not in disabled,
                "word_count": int(b["word_count"]) if b else 0,
                "passage_count": int(b["passage_count"]) if b else 0,
                "mastery_pre": b.get("mastery_pre") if b else None,
                "mastery_post": b.get("mastery_post") if b else None,
                "updated_at": b.get("created_at") if b else (sfile.stat().st_mtime if sealed else 0),
            }
        )
    # Sort: pinned first, then sealed, then by size/name
    out.sort(key=lambda x: (not x["pinned"], not x["sealed"], x["domain"], x["name"].lower()))
    return out


def _read_optional_json(path: Path) -> Optional[dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _is_worker_running() -> bool:
    with _worker_lock:
        return _worker_proc is not None and _worker_proc.poll() is None


def _spawn_sleep_worker() -> dict[str, Any]:
    """Launch the durable One-Model-at-a-Time GPU Sleep Study worker subprocess."""
    global _worker_proc
    with _worker_lock:
        if _worker_proc is not None and _worker_proc.poll() is None:
            return {"started": False, "already_running": True, "pid": _worker_proc.pid, "note": "Sleep study worker already running."}
        worker_script = Path(__file__).resolve().parent.parent / "tools" / "dsh_sleep_worker.py"
        if not worker_script.exists():
            return {"started": False, "already_running": False, "pid": None, "note": f"Missing {worker_script}"}
        log_path = DATA_DIR / "dsh_sleep_worker.log"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
        env["LIVING_MIND_DATA"] = str(DATA_DIR)
        env.setdefault("LIVING_MIND_MODEL", os.environ.get("LIVING_MIND_MODEL", "mlx-community/Qwen3.5-4B-MLX-4bit"))
        log_f = open(log_path, "a", encoding="utf-8")
        _worker_proc = subprocess.Popen(
            [sys.executable, str(worker_script)],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        return {"started": True, "already_running": False, "pid": _worker_proc.pid, "note": f"Started GPU sleep worker (PID {_worker_proc.pid})."}


# ─── Request Schemas ──────────────────────────────────────────────────────────

class RouteReq(BaseModel):
    query: str
    include_vault: bool = True
    top_k: int = 3


class VaultSearchReq(BaseModel):
    query: str
    book_ids: Optional[list[str]] = None
    top_k: int = 4


class VerifyQuotesReq(BaseModel):
    text: str
    book_ids: Optional[list[str]] = None


class MemorizeReq(BaseModel):
    title: str = ""
    content: str = ""
    file_path: str = ""
    domain: str = "custom_memory"
    queue_study: bool = True
    run_now: bool = False


class UpdateLobeReq(BaseModel):
    pinned: Optional[bool] = None
    enabled: Optional[bool] = None
    name: Optional[str] = None
    domain: Optional[str] = None


class SettingsReq(BaseModel):
    auto_memorize: Optional[bool] = None
    auto_sleep_study: Optional[bool] = None


class AutoDetectReq(BaseModel):
    user_text: str
    assistant_text: str = ""
    session_id: str = "default"


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
@app.get("/api/health")
def health():
    return {
        "ok": True,
        "mode": "cpu_bridge_zero_gpu",
        "data_dir": str(DATA_DIR),
        "sealed_lobes": len(router.available_trained_lobes()),
        "worker_running": _is_worker_running(),
    }


@app.get("/api/traces/live")
def api_live_traces(limit: int = 25):
    return {"traces": read_recent_traces(limit=max(1, min(limit, 100)))}


@app.get("/api/hub")
def get_hub():
    lobes = _discover_all_lobes()
    sealed = [l for l in lobes if l["sealed"]]
    jobs = queue.list_jobs(limit=20)
    pending_jobs = [j for j in jobs if j["status"] == "pending"]
    lease_holder = gpu_lease.current_holder()
    with _state_lock:
        cfg = {
            "auto_memorize": bool(_bridge_state.get("auto_memorize", True)),
            "auto_sleep_study": bool(_bridge_state.get("auto_sleep_study", True)),
        }

    # Include compact benchmark summaries when present
    bible_sum = _read_optional_json(DATA_DIR / "bible_mastery" / "summary.json")
    acad_sum = _read_optional_json(DATA_DIR / "academic" / "summary.json")
    aaa_sum = _read_optional_json(DATA_DIR / "aaa_after" / "summary.json")

    return {
        "connected": True,
        "mode": "cpu_bridge_zero_gpu",
        "data_dir": str(DATA_DIR),
        "config": cfg,
        "stats": {
            "total_lobes": len(lobes),
            "sealed_lobes": len(sealed),
            "pinned_lobes": sum(1 for l in lobes if l["pinned"]),
            "total_lobe_mb": round(sum(l["size_mb"] for l in sealed), 2),
            "total_vault_words": sum(l["word_count"] for l in lobes),
            "total_vault_passages": sum(l["passage_count"] for l in lobes),
            "pending_sleep_jobs": len(pending_jobs),
            "gpu_overhead_gb": 0.0,
        },
        "gpu_lease": lease_holder,
        "worker_running": _is_worker_running(),
        "lobes": lobes,
        "branches": get_branch_overview(LOBES_DIR),
        "sleep_jobs": jobs[:12],
        "recent_tools": list(_tool_events)[:25],
        "benchmarks": {
            "recent_traces": read_recent_traces(limit=25),
            "bible": {
                "before_pct": bible_sum["before_base_qwen4"]["pass_pct"],
                "after_shards_pct": bible_sum["after_6_shards_closed_book"]["pass_pct"],
                "after_master_pct": bible_sum.get("after_avg_knots_r32", {}).get("pass_pct"),
            }
            if bible_sum and "before_base_qwen4" in bible_sum
            else None,
            "academic": acad_sum.get("subjects") if acad_sum else None,
            "gaming_aaa": {
                "trapper_cabin": aaa_sum.get("after_trapper_cabin_score"),
                "modern_studio": aaa_sum.get("after_modern_studio_score"),
            }
            if aaa_sum
            else None,
        },
    }


@app.post("/api/settings")
def update_settings(req: SettingsReq):
    with _state_lock:
        if req.auto_memorize is not None:
            _bridge_state["auto_memorize"] = bool(req.auto_memorize)
        if req.auto_sleep_study is not None:
            _bridge_state["auto_sleep_study"] = bool(req.auto_sleep_study)
        _save_state(_bridge_state)
        out = {
            "auto_memorize": _bridge_state["auto_memorize"],
            "auto_sleep_study": _bridge_state["auto_sleep_study"],
        }
    _log_tool_event("lm_settings", "auto_learn", f"Auto-Memorize={out['auto_memorize']} · Auto-Sleep={out['auto_sleep_study']}")
    return {"ok": True, **out}


@app.post("/api/route")
def route_lobes(req: RouteReq):
    t0 = time.perf_counter()
    with _state_lock:
        st = _refresh_state_if_changed()
        pinned = list(st.get("pinned_lobes", []))
        disabled = set(st.get("disabled_lobes", []))

    route = router.route(req.query)
    active = [a for a in route.active_lobes if a["book_id"] not in disabled]
    # Merge pinned lobes (if not disabled)
    seen = {a["book_id"] for a in active}
    for pid in pinned:
        if pid not in disabled and pid not in seen:
            active.insert(0, {"book_id": pid, "title": pid, "weight": 1.0, "pinned": True})
            seen.add(pid)

    exec_mode, mode_reason = choose_execution_mode(active)
    hits_out = []
    vault_ms = 0.0
    # Only search the vault when routing woke something; otherwise casual chat ("hi") gets junk hits
    if req.include_vault and (active or pinned):
        bids = [a["book_id"] for a in active if vault.get_book(a["book_id"])] or None
        hits, vault_ms = vault.search(req.query, book_ids=bids, top_k=req.top_k)
        hits_out = [h.to_dict() for h in hits]

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    woken_ids = [a["book_id"] for a in active]
    _log_tool_event(
        "lm_route_lobes",
        "route",
        f"Woke {len(woken_ids)} lobe(s) [{exec_mode}]: {', '.join(woken_ids[:3]) or 'base'} ({elapsed_ms} ms)",
        ms=elapsed_ms,
        lobes=woken_ids,
        detail=req.query[:180],
    )
    return {
        "route_ms": route.route_ms,
        "vault_ms": vault_ms,
        "total_ms": elapsed_ms,
        "execution_mode": exec_mode,
        "mode_reason": mode_reason,
        "active_lobes": active,
        "vault_hits": hits_out,
    }


@app.post("/api/vault/search")
def vault_search(req: VaultSearchReq):
    hits, ms = vault.search(req.query, book_ids=req.book_ids or None, top_k=req.top_k)
    wv = _get_world_vault()
    if wv is not None and not req.book_ids:
        w_hits, w_ms = wv.search(req.query, top_k=max(2, req.top_k // 2))
        ms = round(ms + w_ms, 1)
        hits = sorted([*hits, *w_hits], key=lambda h: float(getattr(h, "score", 0.0)), reverse=True)[: req.top_k]
    _log_tool_event(
        "lm_vault_search",
        "vault",
        f"Vault search: {len(hits)} exact hit(s) in {ms} ms",
        ms=ms,
        lobes=sorted({h.book_id for h in hits}),
        detail=req.query[:180],
    )
    return {"query": req.query, "elapsed_ms": ms, "hits": [h.to_dict() for h in hits]}


_ABSOLUTE_CLAIM_RE = re.compile(
    r"\b(exactly|only|never|always|every|all|none|no one|the first|the last|the only|\w+\s+(?:lines|times|verses|mentions))\b",
    re.IGNORECASE,
)
_CLAIM_STOP = frozenset(
    "about after again against because before being between could doing during every from have having "
    "here itself might other should since still their there these they this those through under until "
    "were what when where which while with would your into also than then them some such".split()
)


def _check_claims(text: str, book_ids: Optional[list[str]]) -> list[str]:
    """Flag sentences whose content is not supported by any retrieved passage (commentary/hallucination risk)
    and absolute claims ('exactly five', 'only', 'never') that need a source. Quoted verse text is skipped
    because verify_quotes already handles it."""
    no_quotes = re.sub(r"[\"“][^\"”]{12,}[\"”]", " ", text)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", no_quotes) if len(s.strip()) > 20]
    notes: list[str] = []
    for s in sentences[:25]:
        absolute = _ABSOLUTE_CLAIM_RE.search(s)
        words = {w for w in re.findall(r"[a-z]{5,}", s.lower()) if w not in _CLAIM_STOP}
        if len(words) < 4 and not absolute:
            continue
        if not words:
            continue
        hits, _ = vault.search(s, book_ids=book_ids, top_k=3)
        corpus = " ".join(h.text.lower() for h in hits)
        support = sum(1 for w in words if w in corpus) / len(words)
        # Absolute/exact-count claims ("exactly five lines in the whole Bible", "only", "never", "all")
        # can never be proven by partial overlap with top-3 passages; require near-verbatim grounding.
        is_unsupported = (support < 0.85) if absolute else (support < 0.35)
        if is_unsupported:
            tag = "UNSUPPORTED" + (" + ABSOLUTE CLAIM" if absolute else "")
            notes.append(f"{tag} ({int(support * 100)}% grounded): {s[:160]}")
    return notes


@app.post("/api/vault/verify_quotes")
def verify_quotes(req: VerifyQuotesReq):
    t0 = time.perf_counter()
    checks = vault.verify_quotes(req.text, book_ids=req.book_ids or None)
    claim_notes = _check_claims(req.text, req.book_ids or None)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    verified = sum(1 for c in checks if c.get("verified"))
    _log_tool_event(
        "lm_verify_quotes",
        "verify",
        f"Verified {verified}/{len(checks)} quote(s), {len(claim_notes)} unsupported claim(s) ({ms} ms)",
        ms=ms,
    )
    return {"elapsed_ms": ms, "verified": verified, "total": len(checks), "checks": checks, "claim_notes": claim_notes}


_SAFE_LOBE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
_ALLOWED_DOC_EXTS = {".txt", ".md", ".markdown", ".pdf", ".rst", ".csv", ".json", ".jsonl"}
_BLOCKED_PATH_PARTS = {".ssh", ".aws", ".gnupg", ".kube", ".config", "Keychains", "etc", "private"}


def _validate_lobe_id(lobe_id: str) -> str:
    lid = (lobe_id or "").strip()
    if not _SAFE_LOBE_ID_RE.match(lid) or ".." in lid:
        raise HTTPException(status_code=400, detail="Invalid lobe_id format.")
    return lid


def _validate_doc_path(raw_path: str) -> Path:
    fp = Path(raw_path).expanduser().resolve()
    if not fp.exists() or not fp.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {fp.name}")
    if fp.name.startswith(".env") or fp.suffix.lower() not in _ALLOWED_DOC_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{fp.suffix}'. Allowed: {sorted(_ALLOWED_DOC_EXTS)}")
    if any(part in _BLOCKED_PATH_PARTS for part in fp.parts):
        raise HTTPException(status_code=403, detail="Access to sensitive system or credential directories is blocked.")
    return fp


@app.post("/api/memorize")
def memorize(req: MemorizeReq):
    t0 = time.perf_counter()
    raw_text = req.content.strip()
    source_name = "dsh_memory.md"
    title = req.title.strip()

    if req.file_path.strip():
        fp = _validate_doc_path(req.file_path.strip())
        raw_text = extract_text_from_file(fp)
        source_name = fp.name
        if not title:
            title = fp.stem.replace("_", " ").replace("-", " ").title()

    if len(raw_text) < 20:
        raise HTTPException(status_code=400, detail="Content too short to memorize (need >= 20 chars).")
    if not title:
        first_line = raw_text.splitlines()[0].lstrip("#").strip()[:60]
        title = first_line or f"Memory {time.strftime('%Y-%m-%d %H:%M')}"

    info = vault.ingest_book(title=title, raw_text=raw_text, source_name=source_name)
    vault.set_book_domain(info["book_id"], req.domain or "custom_memory")

    job_id = None
    worker_res = None
    if req.queue_study:
        job_id = queue.enqueue_job(
            kind="book_study",
            target_id=info["book_id"],
            payload={"title": title, "domain": req.domain, "source": source_name},
        )
        with _state_lock:
            auto_sleep = bool(_bridge_state.get("auto_sleep_study", True))
        if req.run_now or auto_sleep:
            worker_res = _spawn_sleep_worker()

    ms = round((time.perf_counter() - t0) * 1000, 1)
    _log_tool_event(
        "lm_memorize",
        "memorize",
        f"Memorized '{title}' ({info['word_count']} words -> Vault + job #{job_id})",
        ms=ms,
        lobes=[info["book_id"]],
        detail=f"domain={req.domain}, worker={worker_res}",
    )
    return {
        "ok": True,
        "book": info,
        "sleep_job_id": job_id,
        "worker": worker_res,
        "elapsed_ms": ms,
    }


@app.post("/api/lobes/{lobe_id}/update")
def update_lobe(lobe_id: str, req: UpdateLobeReq):
    lobe_id = _validate_lobe_id(lobe_id)
    with _state_lock:
        pinned = set(_bridge_state.get("pinned_lobes", []))
        disabled = set(_bridge_state.get("disabled_lobes", []))
        names = dict(_bridge_state.get("custom_names", {}))
        domains = dict(_bridge_state.get("lobe_domains", {}))

        if req.pinned is True:
            pinned.add(lobe_id)
        elif req.pinned is False:
            pinned.discard(lobe_id)

        if req.enabled is True:
            disabled.discard(lobe_id)
        elif req.enabled is False:
            disabled.add(lobe_id)
            pinned.discard(lobe_id)

        if req.name is not None and req.name.strip():
            names[lobe_id] = req.name.strip()[:80]
        if req.domain is not None and req.domain.strip():
            domains[lobe_id] = req.domain.strip()[:40]
            try:
                vault.set_book_domain(lobe_id, req.domain.strip()[:40])
            except Exception:
                pass

        _bridge_state["pinned_lobes"] = sorted(pinned)
        _bridge_state["disabled_lobes"] = sorted(disabled)
        _bridge_state["custom_names"] = names
        _bridge_state["lobe_domains"] = domains
        _save_state(_bridge_state)

    _log_tool_event(
        "lm_manage_lobes",
        "manage",
        f"Updated '{lobe_id}' (pin={req.pinned}, enabled={req.enabled}, name={req.name})",
        lobes=[lobe_id],
    )
    return {"ok": True, "lobe_id": lobe_id}


@app.post("/api/lobes/{lobe_id}/study")
def queue_lobe_study(lobe_id: str, run_now: bool = True):
    lobe_id = _validate_lobe_id(lobe_id)
    b = vault.get_book(lobe_id)
    if not b:
        raise HTTPException(status_code=404, detail=f"Book/lobe not found in Vault: {lobe_id}")
    job_id = queue.enqueue_job(kind="book_study", target_id=lobe_id, payload={"title": b["title"]})
    worker_res = _spawn_sleep_worker() if run_now else None
    _log_tool_event("lm_run_sleep_study", "sleep", f"Queued Deep Study for '{b['title']}' (job #{job_id})", lobes=[lobe_id])
    return {"ok": True, "lobe_id": lobe_id, "sleep_job_id": job_id, "worker": worker_res}


@app.delete("/api/lobes/{lobe_id}")
def delete_lobe(lobe_id: str):
    lobe_id = _validate_lobe_id(lobe_id)
    try:
        vault.delete_book(lobe_id)
    except Exception:
        pass
    base_resolved = LOBES_DIR.resolve()
    ldir = (LOBES_DIR / lobe_id).resolve()
    if ldir != base_resolved and ldir.is_relative_to(base_resolved) and ldir.exists():
        shutil.rmtree(ldir, ignore_errors=True)
    with _state_lock:
        _bridge_state["pinned_lobes"] = [x for x in _bridge_state.get("pinned_lobes", []) if x != lobe_id]
        _bridge_state["disabled_lobes"] = [x for x in _bridge_state.get("disabled_lobes", []) if x != lobe_id]
        _bridge_state.get("custom_names", {}).pop(lobe_id, None)
        _save_state(_bridge_state)
    _log_tool_event("lm_manage_lobes", "manage", f"Deleted cartridge '{lobe_id}'", lobes=[lobe_id])
    return {"ok": True, "deleted": lobe_id}


@app.post("/api/sleep/run")
def run_sleep_now():
    res = _spawn_sleep_worker()
    _log_tool_event("lm_run_sleep_study", "sleep", res["note"])
    return res


@app.post("/api/auto_detect")
def auto_detect_and_memorize(req: AutoDetectReq):
    """
    Automatic turn-end detector: spots explicit memorize/study requests or dropped book file paths
    and automatically indexes + queues cartridge learning without manual clicks!
    """
    with _state_lock:
        auto_on = bool(_bridge_state.get("auto_memorize", True))
    if not auto_on:
        return {"detected": False, "reason": "auto_memorize_disabled"}

    u = req.user_text.strip()
    if len(u) < 16:
        return {"detected": False, "reason": "too_short"}

    explicit = bool(EXPLICIT_MEMORIZE_RE.search(u))
    path_match = BOOK_PATH_RE.search(u)
    if not explicit and not path_match:
        return {"detected": False, "reason": "no_memorize_signal"}

    # If a real readable book file path was mentioned alongside study/remember intent, memorize the file!
    if path_match and explicit:
        fp = Path(path_match.group(1)).expanduser()
        if fp.exists() and fp.is_file():
            res = memorize(MemorizeReq(file_path=str(fp), domain="auto_learned_books", queue_study=True, run_now=False))
            return {"detected": True, "kind": "book_file", "result": res}

    # Otherwise capture the user's explicit instruction + assistant's crisp synthesis into a clean Memory Note!
    note_title = re.sub(EXPLICIT_MEMORIZE_RE, "", u).strip(" :,-.")[:58] or f"Auto Memory {time.strftime('%H:%M')}"
    note_body = f"# {note_title}\n\n## User Teaching / Fact\n{u}\n"
    if req.assistant_text.strip():
        note_body += f"\n## Verified Context\n{req.assistant_text.strip()[:1200]}\n"
    res = memorize(MemorizeReq(title=note_title, content=note_body, domain="auto_learned", queue_study=True, run_now=False))
    return {"detected": True, "kind": "auto_note", "result": res}


@app.get("/api/tools/recent")
def recent_tools(limit: int = 20):
    return {"events": list(_tool_events)[:limit]}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("LIVING_MIND_DSH_PORT", "8788"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
