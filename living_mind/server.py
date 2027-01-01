from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .brain import LivingBrain
from .branches import DATA_FACTORY_DIR, get_branch_overview
from .cartridge_codec import adapter_size_mb, adapter_weight_path, has_sealed_adapter
from .config import DATA_DIR, DEFAULT_MODEL_ID, LOBES_DIR, SAMPLE_BOOKS_DIR, StudyConfig, ensure_dirs
from .daemon import AutonomousSleepDaemon, compress_lobes_knots_svd
from .execution_trace import build_execution_trace, choose_execution_mode, read_recent_traces
from .iq_engine import IQSocietyEngine
from .router import GuardedLobeRouter
from .study_engine import StudyEngine
from .vault import ExactVault, extract_text_from_file

ensure_dirs()

app = FastAPI(title="Living Mind V4 — Local Multi-LoRA Book Studio", version="0.4.0")

vault = ExactVault()
router = GuardedLobeRouter(vault)
brain = LivingBrain(DEFAULT_MODEL_ID)
study_engine = StudyEngine(vault, brain)
daemon = AutonomousSleepDaemon(vault, brain, study_engine)
iq_engine = IQSocietyEngine(vault, brain)


@app.on_event("startup")
def _start_daemon_watcher():
    daemon.start_background_watcher(poll_seconds=5.0)

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class StudyRequest(BaseModel):
    fine_tune_type: str = "lora"
    rank: int = 16
    scale: float = 2.0
    num_layers: int = 16
    initial_iters: int = 60
    max_rl_rounds: int = 3
    rl_iters_per_round: int = 30
    exam_questions: int = 6
    mastery_target: float = 0.99
    use_context_distillation: bool = True


class ChatRequest(BaseModel):
    message: str
    mode: str = "pure_weights"  # "pure_weights" | "weights_plus_vault"
    compare_base: bool = False
    manual_lobe_weights: Optional[dict[str, float]] = None
    max_tokens: int = 320
    temp: float = 0.25


class DreamRequest(BaseModel):
    book_ids: Optional[list[str]] = None


class SampleLoadRequest(BaseModel):
    filename: str
    auto_study: bool = False


@app.get("/", response_class=HTMLResponse)
def index():
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        return HTMLResponse("<h1>Living Mind UI missing</h1>", status_code=500)
    return FileResponse(str(idx))


@app.get("/health")
@app.get("/api/health")
def health():
    return {
        "ok": True,
        "mode": "book_studio_server",
        "sealed_lobes": len(router.available_trained_lobes()),
        "brain_loaded": brain.model is not None,
    }


@app.get("/api/status")
def get_status():
    books = vault.list_books()
    trained = router.available_trained_lobes()
    samples = sorted(p.name for p in SAMPLE_BOOKS_DIR.glob("*.txt"))

    int8_count = 0
    total_adapter_mb = 0.0
    enriched_books = []
    for b in books:
        bid = b["book_id"]
        lobe_dir = LOBES_DIR / bid
        sealed = has_sealed_adapter(lobe_dir)
        wp = adapter_weight_path(lobe_dir / "adapters") if sealed else None
        is_int8 = bool(wp and wp.name.endswith(".int8.safetensors"))
        sz_mb = adapter_size_mb(lobe_dir) if sealed else 0.0
        if is_int8:
            int8_count += 1
        total_adapter_mb += sz_mb
        eb = dict(b)
        eb["has_adapter"] = sealed
        eb["adapter_size_mb"] = sz_mb
        eb["adapter_format"] = "INT8" if is_int8 else ("FP16" if sealed else None)
        enriched_books.append(eb)

    # Also expose any standalone sealed LoRA directories not in vault.db (e.g. merged/critic adapters)
    known_ids = {b["book_id"] for b in enriched_books}
    extra_adapters = []
    if LOBES_DIR.exists():
        for d in sorted(LOBES_DIR.iterdir()):
            if not d.is_dir() or d.name in known_ids:
                continue
            if has_sealed_adapter(d):
                wp = adapter_weight_path(d / "adapters")
                is_int8 = bool(wp and wp.name.endswith(".int8.safetensors"))
                sz_mb = adapter_size_mb(d)
                if is_int8:
                    int8_count += 1
                total_adapter_mb += sz_mb
                extra_adapters.append(
                    {
                        "book_id": d.name,
                        "title": d.name.replace("_", " ").title(),
                        "word_count": 0,
                        "chapter_count": 0,
                        "lobe_status": "sealed",
                        "mastery_pre": None,
                        "mastery_post": None,
                        "has_adapter": True,
                        "adapter_size_mb": sz_mb,
                        "adapter_format": "INT8" if is_int8 else "FP16",
                    }
                )

    world_vault_books = 0
    wv_db = DATA_DIR / "world_vault.db"
    if wv_db.exists():
        try:
            import sqlite3
            with sqlite3.connect(str(wv_db)) as conn:
                row = conn.execute("SELECT COUNT(*) FROM books").fetchone()
                world_vault_books = int(row[0]) if row else 0
        except Exception:
            pass

    sealed_total = sum(1 for b in enriched_books if b["has_adapter"]) + len(extra_adapters)
    return {
        "brain": brain.status(),
        "book_count": len(enriched_books),
        "sealed_lobe_count": sealed_total,
        "int8_adapter_count": int8_count,
        "total_adapter_mb": round(total_adapter_mb, 1),
        "world_vault_books": world_vault_books,
        "books": enriched_books + extra_adapters,
        "samples": samples,
        "jobs": study_engine.list_jobs()[:10],
    }


class RoutePreviewRequest(BaseModel):
    query: str


@app.post("/api/route/preview")
def preview_route(req: RoutePreviewRequest):
    q = (req.query or "").strip()
    if not q:
        return {"active_lobes": [], "route_ms": 0.0, "mode": "base_only"}
    dec = router.route(q)
    return dec.to_dict()


@app.post("/api/model/warmup")
def warmup_model():
    brain.ensure_loaded()
    return {"ok": True, "brain": brain.status()}


@app.post("/api/books/upload")
async def upload_book(
    file: UploadFile = File(...),
    title: str = Form(""),
    auto_study: bool = Form(False),
):
    suffix = Path(file.filename or "book.txt").suffix or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)
    try:
        raw_text = extract_text_from_file(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    if len(raw_text.strip()) < 60:
        raise HTTPException(status_code=400, detail="File has too little readable text.")

    clean_title = title.strip() or Path(file.filename or "Untitled Book").stem.replace("_", " ").title()
    info = vault.ingest_book(
        title=clean_title,
        raw_text=raw_text,
        source_name=file.filename or "upload.txt",
    )
    job_info = None
    if auto_study:
        job = study_engine.start_study_async(info["book_id"])
        job_info = job.to_dict()
    return {"book": info, "study_job": job_info}


@app.post("/api/books/load_sample")
def load_sample_book(req: SampleLoadRequest):
    sample_path = SAMPLE_BOOKS_DIR / Path(req.filename).name
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample book not found: {req.filename}")
    raw_text = sample_path.read_text(encoding="utf-8")
    first_line = raw_text.splitlines()[0].lstrip("#").strip() if raw_text else sample_path.stem
    info = vault.ingest_book(
        title=first_line or sample_path.stem.replace("_", " ").title(),
        raw_text=raw_text,
        source_name=sample_path.name,
    )
    job_info = None
    if req.auto_study:
        job = study_engine.start_study_async(info["book_id"])
        job_info = job.to_dict()
    return {"book": info, "study_job": job_info}


@app.get("/api/books/{book_id}")
def get_book_detail(book_id: str):
    book = vault.get_book(book_id)
    if not book:
        raise HTTPException(status_code=404, detail="Book not found")
    report_path = LOBES_DIR / book_id / "exam_report.json"
    exam_report = None
    if report_path.exists():
        import json
        exam_report = json.loads(report_path.read_text())
    return {
        "book": book,
        "chapters": vault.get_chapters(book_id),
        "entity_graph": vault.get_entity_graph(book_id),
        "exam_report": exam_report,
    }


@app.delete("/api/books/{book_id}")
def delete_book(book_id: str):
    vault.delete_book(book_id)
    lobe_dir = LOBES_DIR / book_id
    if lobe_dir.exists():
        shutil.rmtree(lobe_dir, ignore_errors=True)
    brain.reset_to_base()
    return {"ok": True, "deleted": book_id}


@app.post("/api/books/{book_id}/study")
def start_study(book_id: str, req: StudyRequest):
    if not vault.get_book(book_id):
        raise HTTPException(status_code=404, detail="Book not found")
    cfg = StudyConfig(
        fine_tune_type="lora",
        rank=req.rank,
        scale=req.scale,
        num_layers=req.num_layers,
        initial_iters=req.initial_iters,
        max_rl_rounds=req.max_rl_rounds,
        rl_iters_per_round=req.rl_iters_per_round,
        exam_questions=req.exam_questions,
        mastery_target=req.mastery_target,
        use_context_distillation=req.use_context_distillation,
    )
    job = study_engine.start_study_async(book_id, cfg)
    return {"job": job.to_dict()}


@app.get("/api/study/{job_id}")
def get_study_job(job_id: str):
    job = study_engine.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Study job not found")
    return {"job": job}


@app.post("/api/books/{book_id}/fuse")
def fuse_book(book_id: str):
    try:
        res = brain.fuse_lobe_permanently(book_id)
        return {"ok": True, **res}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/xray/lobe/{book_id}")
def xray_lobe(book_id: str):
    try:
        return brain.inspect_lobe_weights(book_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/xray/lobe/{book_id}/full")
def xray_lobe_full(book_id: str):
    """Full transparent Lobe Report Card: Indexing Audit + Weight X-Ray + Closed-Book Exam + Study Trace."""
    import json

    book = vault.get_book(book_id)
    if not book:
        raise HTTPException(status_code=404, detail="Book not found")
    indexing = vault.get_indexing_report(book_id)

    weight_xray = None
    try:
        weight_xray = brain.inspect_lobe_weights(book_id)
    except FileNotFoundError:
        pass

    lobe_dir = LOBES_DIR / book_id
    exam_report = None
    if (lobe_dir / "exam_report.json").exists():
        exam_report = json.loads((lobe_dir / "exam_report.json").read_text())

    trace_text = ""
    if (lobe_dir / "study_trace.log").exists():
        trace_text = (lobe_dir / "study_trace.log").read_text(encoding="utf-8", errors="replace")

    notes_count = 0
    notes_sample = []
    if (lobe_dir / "study_notes.jsonl").exists():
        lines = (lobe_dir / "study_notes.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()
        notes_count = len(lines)
        for ln in lines[:12]:
            try:
                notes_sample.append(json.loads(ln))
            except Exception:
                pass

    return {
        "book": book,
        "indexing": indexing,
        "weight_xray": weight_xray,
        "exam_report": exam_report,
        "study_notes_count": notes_count,
        "study_notes_sample": notes_sample,
        "trace_log": trace_text,
    }


@app.get("/api/xray/active")
def xray_active():
    return brain.active_architecture_xray()


@app.get("/api/vault/search")
def vault_search(q: str, book_id: Optional[str] = None, top_k: int = 6):
    bids = [book_id] if book_id else None
    hits, elapsed_ms = vault.search(q, book_ids=bids, top_k=top_k)
    return {
        "query": q,
        "elapsed_ms": elapsed_ms,
        "hits": [h.to_dict() for h in hits],
    }


@app.post("/api/chat")
def chat(req: ChatRequest):
    # 1. Sub-ms CPU Guarded Lobe Router decides which sleeping lobe(s) to wake!
    route = router.route(
        req.message,
        manual_weights=req.manual_lobe_weights,
    )
    lobe_weights = {a["book_id"]: a["weight"] for a in route.active_lobes}
    active_book_ids = list(lobe_weights.keys())

    # 2. Optional Exact Vault Retrieval (ONLY in weights_plus_vault mode; 0% RAG in pure_weights!)
    hits = []
    vault_ms = 0.0
    if req.mode == "weights_plus_vault":
        hits, vault_ms = vault.search(
            req.message,
            book_ids=active_book_ids or None,
            top_k=4,
        )

    # 3. Choose V5 Execution Mode (prevents SwiGLU dilution on >=2 factual books or >=3 modules!)
    exec_mode, mode_reason = choose_execution_mode(route.active_lobes)
    route_dict = route.to_dict()
    route_dict["execution_mode"] = exec_mode
    route_dict["mode_reason"] = mode_reason

    # 4. Generate from Learned Brain (Single 1.0 / Skill Stack / V5 Multi-Phase 1.0 Sequential)
    if exec_mode == "multiphase_sequential":
        ctx_by_lobe: dict[str, str] = {}
        if req.mode == "weights_plus_vault" and hits:
            for h in hits:
                ctx_by_lobe[h.book_id] = (ctx_by_lobe.get(h.book_id, "") + f"\n{h.citation()}: {h.text[:450]}").strip()
        learned_out = brain.generate_multiphase(
            user_query=req.message,
            active_lobes=route.active_lobes,
            max_tokens=req.max_tokens,
            temp=req.temp,
            vault_context_by_lobe=ctx_by_lobe or None,
        )
    else:
        if req.mode == "weights_plus_vault" and hits:
            context_blocks = []
            for h in hits:
                snippet = h.text
                if h.prev_text:
                    snippet = f"{h.prev_text[-220:]}\n{snippet}"
                if h.next_text:
                    snippet = f"{snippet}\n{h.next_text[:220]}"
                context_blocks.append(f"{h.citation()} ({h.chapter_title}):\n{snippet}")
            sys_prompt = (
                "You are Living Mind. Use your learned neural intuition AND the exact verified passages "
                "from your Lossless Vault below. Cite passages like [Book · Ch.X, ¶Y]. "
                "If you quote directly, quote character-for-character from the passages. "
                "If a detail is not in the passages or your memory, say so honestly."
            )
            user_content = (
                "VERIFIED VAULT PASSAGES:\n\n"
                + "\n\n---\n\n".join(context_blocks)
                + f"\n\nUSER QUESTION:\n{req.message}"
            )
        else:
            lobe_names = ", ".join(a["title"] for a in route.active_lobes)
            if lobe_names:
                sys_prompt = (
                    f"You are Living Mind operating in PURE WEIGHTS MODE (zero external lookup). "
                    f"Your active neural book lobes are: {lobe_names}. "
                    f"Answer directly and accurately from your learned weights."
                )
            else:
                sys_prompt = (
                    "You are Living Mind operating in PURE WEIGHTS MODE (zero external lookup). "
                    "Answer accurately and concisely."
                )
            user_content = req.message

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ]
        learned_out = brain.generate_text(
            messages=messages,
            lobe_weights=lobe_weights,
            max_tokens=req.max_tokens,
            temp=req.temp,
        )

    # 5. Deterministic Exact-Quote Verification Gate
    quote_checks = vault.verify_quotes(
        learned_out["text"],
        book_ids=active_book_ids or None,
    )

    # 6. Full Transparent Execution Trace (logged to data_*/traces/live_execution.jsonl)
    citations_dicts = [h.to_dict() for h in hits]
    trace = build_execution_trace(
        query=req.message,
        rag_mode=req.mode,
        route_dict=route_dict,
        execution_mode=exec_mode,
        mode_reason=mode_reason,
        learned_out=learned_out,
        citations=citations_dicts,
        vault_ms=vault_ms,
    )

    # 7. Optional Before-vs-After Split Comparison (Pure Base Weights, 0 lobes, 0 RAG!)
    base_out = None
    if req.compare_base:
        base_out = brain.generate_text(
            messages=[
                {"role": "system", "content": "Answer concisely and factually from your own memory. If you do not know, say so."},
                {"role": "user", "content": req.message},
            ],
            lobe_weights={},
            max_tokens=req.max_tokens,
            temp=req.temp,
        )

    return {
        "mode": req.mode,
        "route": route_dict,
        "learned": learned_out,
        "base_comparison": base_out,
        "vault_ms": vault_ms,
        "citations": citations_dicts,
        "quote_checks": quote_checks,
        "trace": trace,
    }


@app.get("/api/traces/live")
def get_live_traces(limit: int = 20):
    return {"traces": read_recent_traces(limit=max(1, min(limit, 100)))}


@app.get("/api/dreams")
def list_dreams():
    return {"dreams": study_engine.list_dreams()}


@app.post("/api/dreams/synthesize")
def create_dream(req: DreamRequest):
    try:
        entry = study_engine.synthesize_dream(req.book_ids)
        return {"dream": entry}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ─── V3 Autonomous Sleep Daemon, IQ Society, Critic & KnOTS SVD Endpoints ───

class TwoHatGameRequest(BaseModel):
    title: str = "Neon Dodger"
    prompt: str
    allow_teacher_escalation: bool = False


class NeuroSymbolicRequest(BaseModel):
    question: str
    max_turns: int = 3


class KnotsCompressRequest(BaseModel):
    lobe_ids: list[str]
    output_lobe_id: str
    target_rank: int = 16


@app.get("/api/daemon/status")
def daemon_status():
    return daemon.status()


@app.post("/api/daemon/scan_inbox")
def daemon_scan_inbox():
    ingested = daemon.scan_inbox_once()
    return {"ingested": ingested, "status": daemon.status()}


@app.post("/api/daemon/run_next_sleep")
def daemon_run_next_sleep():
    res = daemon.process_next_sleep_job()
    return {"ran": res, "status": daemon.status()}


@app.post("/api/iq/two_hat_game")
def iq_two_hat_game(req: TwoHatGameRequest):
    try:
        return iq_engine.build_game_with_two_hat_society(
            task_prompt=req.prompt,
            best_of_n=2,
            allow_teacher_escalation=req.allow_teacher_escalation,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/iq/neuro_symbolic")
def iq_neuro_symbolic(req: NeuroSymbolicRequest):
    try:
        return iq_engine.solve_neuro_symbolic(req.question, max_rounds=req.max_turns)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/lobes/knots_compress")
def knots_compress(req: KnotsCompressRequest):
    try:
        return compress_lobes_knots_svd(
            lobe_ids=req.lobe_ids,
            output_lobe_id=req.output_lobe_id,
            target_rank=req.target_rank,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/vault/multihop/{book_id}")
def vault_multihop(book_id: str, limit: int = 12):
    return {"book_id": book_id, "chains": vault.find_multihop_chains(book_id, limit=limit)}


@app.get("/api/forge/runs")
def list_forge_runs():
    import json

    forge_dir = DATA_DIR / "forge"
    if not forge_dir.exists():
        return {"runs": []}
    runs = []
    for d in sorted(forge_dir.glob("run_*"), reverse=True):
        if not d.is_dir():
            continue
        summary = None
        sfile = d / "summary.json"
        if sfile.exists():
            try:
                summary = json.loads(sfile.read_text(encoding="utf-8"))
            except Exception:
                pass
        html_files = sorted(p.name for p in d.glob("*.html"))
        runs.append(
            {
                "run_name": d.name,
                "has_arena": (d / "arena.html").exists(),
                "arena_url": f"/forge/{d.name}/arena.html" if (d / "arena.html").exists() else None,
                "html_files": html_files,
                "summary": summary,
            }
        )
    return {"runs": runs}


@app.get("/api/branches")
def get_branches():
    return {"branches": get_branch_overview()}


@app.get("/api/traces")
def list_frontier_traces():
    import json

    tdir = DATA_FACTORY_DIR / "frontier_logs"
    if not tdir.exists():
        return {"traces": []}
    traces = []
    for fp in sorted(tdir.glob("*.jsonl")):
        rows = []
        for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
        planner = [r for r in rows if r.get("train_role") != "mask_observation" and r.get("step_type") != "observe_sandbox"]
        thinking = [r for r in rows if (r.get("thinking_raw") or r.get("thinking") or "").strip()]
        recoveries = [r for r in rows if r.get("train_role") == "chosen_recovery_turn" or r.get("step_type") == "surgical_fix"]
        sample_think = (thinking[0].get("thinking_compressed") or thinking[0].get("thinking_raw") or thinking[0].get("thinking") or "")[:260] if thinking else ""
        traces.append(
            {
                "name": fp.name,
                "size_kb": round(fp.stat().st_size / 1024, 1),
                "total_records": len(rows),
                "planner_turns": len(planner),
                "thinking_turns": len(thinking),
                "surgical_recovery_turns": len(recoveries),
                "sample_thinking": sample_think,
            }
        )
    return {"traces": traces}


@app.get("/api/traces/{trace_name}")
def get_frontier_trace(trace_name: str, limit: int = 30):
    import json

    if "/" in trace_name or ".." in trace_name or not trace_name.endswith(".jsonl"):
        raise HTTPException(status_code=400, detail="Invalid trace name")
    fp = (DATA_FACTORY_DIR / "frontier_logs" / trace_name).resolve()
    base = (DATA_FACTORY_DIR / "frontier_logs").resolve()
    if not str(fp).startswith(str(base)) or not fp.exists():
        raise HTTPException(status_code=404, detail="Trace not found")
    rows = []
    for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.strip():
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
    return {"name": trace_name, "total_records": len(rows), "records": rows[:limit]}


@app.get("/forge/{run_name}/{filename}")
def serve_forge_file(run_name: str, filename: str):
    if "/" in run_name or ".." in run_name or "/" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid forge path")
    target = (DATA_DIR / "forge" / run_name / filename).resolve()
    base = (DATA_DIR / "forge").resolve()
    if not str(target).startswith(str(base)) or not target.exists():
        raise HTTPException(status_code=404, detail="Forge artifact not found")
    return FileResponse(str(target))
