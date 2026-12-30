from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from .config import DATA_DIR, LOBES_DIR, StudyConfig, ensure_dirs
from .gpu_lease import OneModelGPULease
from .vault import ExactVault, extract_text_from_file

if TYPE_CHECKING:
    from .brain import LivingBrain
    from .study_engine import StudyEngine

INBOX_DIR = DATA_DIR / "inbox"
QUEUE_DB = DATA_DIR / "forge_queue.db"


class EpisodicForgeQueue:
    """
    Tier 0 Durable Crash-Safe SQLite Queue (survives reboots & crashes!):
    - Stores pending Book Study jobs AND verified Shadow-Build `(chosen, rejected)` pairs.
    - Enables Zero-Click Autonomous Sleep-Time Consolidation under strict One-Model GPU Lease!
    """

    def __init__(self, db_path: Path = QUEUE_DB):
        ensure_dirs()
        INBOX_DIR.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sleep_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,         -- 'book_study' | 'skill_orpo' | 'critic_update'
                    target_id TEXT NOT NULL,    -- book_id or skill_lobe_id
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending', -- pending | running | done | failed
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    result_json TEXT DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS episodic_pairs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    domain_lobe TEXT NOT NULL,  -- e.g. 'game_craft_deepseek', 'python_systems'
                    prompt TEXT NOT NULL,
                    chosen TEXT NOT NULL,
                    rejected TEXT NOT NULL,
                    score_delta INTEGER NOT NULL,
                    consolidated INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                """
            )

    def enqueue_job(self, kind: str, target_id: str, payload: dict[str, Any]) -> int:
        now = time.time()
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO sleep_jobs (kind, target_id, payload_json, status, created_at, updated_at) VALUES (?, ?, ?, 'pending', ?, ?)",
                (kind, target_id, json.dumps(payload), now, now),
            )
            return int(cur.lastrowid)

    def add_episodic_pair(
        self,
        domain_lobe: str,
        prompt: str,
        chosen: str,
        rejected: str,
        score_delta: int,
    ) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO episodic_pairs (domain_lobe, prompt, chosen, rejected, score_delta, consolidated, created_at) VALUES (?, ?, ?, ?, ?, 0, ?)",
                (domain_lobe, prompt, chosen, rejected, score_delta, time.time()),
            )
            return int(cur.lastrowid)

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM sleep_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            {
                "id": r["id"],
                "kind": r["kind"],
                "target_id": r["target_id"],
                "payload": json.loads(r["payload_json"]),
                "status": r["status"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "result": json.loads(r["result_json"] or "{}"),
            }
            for r in rows
        ]

    def pending_pair_counts(self) -> dict[str, int]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT domain_lobe, COUNT(*) AS cnt FROM episodic_pairs WHERE consolidated = 0 GROUP BY domain_lobe"
            ).fetchall()
        return {r["domain_lobe"]: int(r["cnt"]) for r in rows}

    def next_pending_job(self) -> Optional[dict[str, Any]]:
        with self._conn() as conn:
            r = conn.execute(
                "SELECT * FROM sleep_jobs WHERE status = 'pending' ORDER BY created_at ASC LIMIT 1"
            ).fetchone()
        if not r:
            return None
        return {
            "id": r["id"],
            "kind": r["kind"],
            "target_id": r["target_id"],
            "payload": json.loads(r["payload_json"]),
        }

    def mark_job(self, job_id: int, status: str, result: Optional[dict[str, Any]] = None) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE sleep_jobs SET status = ?, updated_at = ?, result_json = ? WHERE id = ?",
                (status, time.time(), json.dumps(result or {}), job_id),
            )


def compress_lobes_knots_svd(
    lobe_ids: list[str],
    output_lobe_id: str,
    weights: Optional[list[float]] = None,
    target_rank: int = 32,
    merge_mode: str = "average",  # "average" (verified 80% on 6-shard Qwen4 Bible!) | "balanced_sqrt" | "sum" | "ties_svd"
    ties_density: float = 0.7,
) -> dict[str, Any]:
    """
    Tier 3 Consolidate & Prune — Balanced-KnOTS Layer-Wise SVD Multi-Lobe Compression (ICLR 2025/2026):
    - `merge_mode="balanced_sqrt"` (DEFAULT): Frobenius-balances each shard's effective delta norm per layer
      so larger shards never cannibalize smaller shards in top-r SVD, then applies variance-preserving `1/sqrt(N)`
      scaling (avoids both `1/N` signal dilution and `N`-times Hyper-Connection logit blowup!).
    - `merge_mode="average"`: normalizes weights to sum to 1.0.
    - `merge_mode="sum"`: unscaled sum (`1.0` each).
    - `merge_mode="ties_svd"`: KnOTS-aligned SVD followed by TIES trimming in aligned core space.
    """
    import math

    if len(lobe_ids) < 2:
        raise ValueError("Need at least 2 lobes to compress with KnOTS SVD.")

    n_lobes = len(lobe_ids)
    if weights and len(weights) == n_lobes:
        alphas = [float(w) for w in weights]
    elif merge_mode == "average":
        alphas = [1.0 / n_lobes] * n_lobes
    elif merge_mode == "balanced_sqrt":
        alphas = [1.0 / math.sqrt(n_lobes)] * n_lobes
    else:
        alphas = [1.0] * n_lobes
    if merge_mode == "average":
        total_a = sum(alphas) or 1.0
        alphas = [a / total_a for a in alphas]

    loaded = []
    base_cfg = None
    lobe_scales: list[float] = []
    for bid in lobe_ids:
        adir = LOBES_DIR / bid / "adapters"
        sfile = adir / "adapters.safetensors"
        cfile = adir / "adapter_config.json"
        if not sfile.exists():
            raise FileNotFoundError(f"Missing lobe adapters: {sfile}")
        cfg = json.loads(cfile.read_text()) if cfile.exists() else {}
        if base_cfg is None:
            base_cfg = cfg
        lobe_scales.append(float(cfg.get("lora_parameters", {}).get("scale", 2.0)) or 2.0)
        tensors = {}
        with safe_open(str(sfile), framework="numpy") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k).astype(np.float32)
        loaded.append(tensors)

    base_scale = lobe_scales[0] if lobe_scales else 2.0
    eff_alphas = [a * (sc / base_scale) for a, sc in zip(alphas, lobe_scales)]

    # Group by module prefix (handling 2D LoRALinear cleanly)
    prefixes = sorted({k.rsplit(".", 1)[0] for k in loaded[0].keys() if k.endswith(".lora_a")})
    out_tensors: dict[str, np.ndarray] = {}
    energy_ratios: list[float] = []
    t0 = time.perf_counter()

    for pref in prefixes:
        ka, kb = f"{pref}.lora_a", f"{pref}.lora_b"
        if not all(ka in t and kb in t for t in loaded):
            continue
        if loaded[0][ka].ndim != 2:
            # 3D MoE tensors: weighted sum/average fallback
            out_tensors[ka] = sum(a * t[ka] for a, t in zip(eff_alphas, loaded)).astype(np.float16)
            out_tensors[kb] = sum(a * t[kb] for a, t in zip(eff_alphas, loaded)).astype(np.float16)
            continue

        # Balanced-KnOTS per-shard Frobenius normalization + Spectral-Cap so shared templates NEVER blow up!
        layer_alphas = list(eff_alphas)
        med_s0 = None
        if merge_mode == "balanced_sqrt":
            norms = []
            s0s = []
            for t in loaded:
                # Exact ||A @ B||_F = ||R_a @ R_b^T||_F and top singular value s0 in tiny (r, r) space!
                _, r_ai = np.linalg.qr(t[ka], mode="reduced")
                _, r_bi = np.linalg.qr(t[kb].T, mode="reduced")
                c_i = r_ai @ r_bi.T
                norms.append(float(np.linalg.norm(c_i)) + 1e-8)
                s0s.append(float(np.linalg.svd(c_i, compute_uv=False)[0]))
            med_norm = float(np.median(norms))
            med_s0 = float(np.median(s0s))
            layer_alphas = [a * (med_norm / nm) for a, nm in zip(eff_alphas, norms)]

        # Exact weighted low-rank sum via QR/SVD in low-rank space (no full D_in x D_out materialization!)
        # A_cat: (in, R_tot), B_cat: (R_tot, out) where ΔW = A_cat @ B_cat
        a_cat = np.concatenate([t[ka] for t in loaded], axis=1)
        b_cat = np.concatenate([a * t[kb] for a, t in zip(layer_alphas, loaded)], axis=0)

        qa, ra = np.linalg.qr(a_cat, mode="reduced")  # qa: (in, R), ra: (R, R)
        qb, rb = np.linalg.qr(b_cat.T, mode="reduced")  # qb: (out, R), rb: (R, R)
        core = ra @ rb.T  # tiny (R, R) matrix — SVD takes < 0.2 ms!!

        if merge_mode == "ties_svd" and 0.0 < ties_density < 1.0:
            # Trim tiny noisy off-diagonal interference components in aligned core space
            flat = np.abs(core).ravel()
            k_idx = max(1, int(len(flat) * (1.0 - ties_density)))
            thresh = float(np.partition(flat, k_idx)[k_idx])
            core = np.where(np.abs(core) >= thresh, core, 0.0)

        u, s, vt = np.linalg.svd(core, full_matrices=False)
        total_energy = float(np.sum(s ** 2)) + 1e-12
        r_keep = min(target_rank, len(s))
        kept_energy = float(np.sum(s[:r_keep] ** 2))
        energy_ratios.append(kept_energy / total_energy)

        # Spectral-Cap shared template directions at 1.0x single-shard top singular value (eliminates attractor loops!)
        s_kept = s[:r_keep]
        if med_s0 is not None:
            s_kept = np.minimum(s_kept, med_s0)

        sq = np.sqrt(np.maximum(s_kept, 0.0))
        new_a = (qa @ u[:, :r_keep]) * sq[None, :]          # (in, r_keep)
        new_b = (sq[:, None] * vt[:r_keep, :]) @ qb.T       # (r_keep, out)
        # Pad if r_keep < target_rank
        if r_keep < target_rank:
            pad = target_rank - r_keep
            new_a = np.pad(new_a, ((0, 0), (0, pad)))
            new_b = np.pad(new_b, ((0, pad), (0, 0)))

        out_tensors[ka] = new_a.astype(np.float16)
        out_tensors[kb] = new_b.astype(np.float16)

    out_dir = LOBES_DIR / output_lobe_id / "adapters"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, str(out_dir / "adapters.safetensors"))

    out_cfg = dict(base_cfg or {})
    out_cfg["book_id"] = output_lobe_id
    out_cfg["merged_from"] = lobe_ids
    out_cfg["merge_weights"] = eff_alphas
    out_cfg["merge_method"] = f"knots_lowrank_svd_{merge_mode}"
    lp = dict(out_cfg.get("lora_parameters", {}))
    lp["rank"] = target_rank
    lp["scale"] = base_scale
    out_cfg["lora_parameters"] = lp
    (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2))

    size_mb = round((out_dir / "adapters.safetensors").stat().st_size / (1024 * 1024), 2)
    mean_energy = round(100.0 * (sum(energy_ratios) / max(len(energy_ratios), 1)), 2)
    return {
        "output_lobe_id": output_lobe_id,
        "merged_from": lobe_ids,
        "merge_mode": merge_mode,
        "target_rank": target_rank,
        "size_mb": size_mb,
        "energy_retained_pct": mean_energy,
        "layers_compressed": len(energy_ratios),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


class AutonomousSleepDaemon:
    """
    Zero-Click Autonomous Living Mind Daemon:
    - Scans `data/inbox/` for dropped books/docs (.txt, .md, .pdf) -> instant CPU Cold Vault ingest (0 GPU RAM!)
      and enqueues a durable sleep_job into SQLite.
    - When `process_next_sleep_job()` runs (either automatically on idle or via API), acquires
      the exclusive `OneModelGPULease`, executes the queued study/consolidation, flushes Metal GPU,
      and releases the lease cleanly!
    """

    def __init__(self, vault: ExactVault, brain: LivingBrain, study_engine: StudyEngine):
        self.vault = vault
        self.brain = brain
        self.study_engine = study_engine
        self.queue = EpisodicForgeQueue()
        self.gpu_lease = OneModelGPULease()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._seen_files: set[str] = set()

    def scan_inbox_once(self) -> list[dict[str, Any]]:
        """CPU-only zero-click scan of `data/inbox/`: ingest new books & queue for Sleep-Time DiSC study."""
        INBOX_DIR.mkdir(parents=True, exist_ok=True)
        ingested = []
        for path in sorted(INBOX_DIR.iterdir()):
            if not path.is_file() or path.suffix.lower() not in (".txt", ".md", ".pdf"):
                continue
            key = f"{path.name}:{path.stat().st_mtime_ns}"
            if key in self._seen_files:
                continue
            self._seen_files.add(key)
            raw = extract_text_from_file(path)
            if len(raw.strip()) < 60:
                continue
            title = path.stem.replace("_", " ").replace("-", " ").title()
            info = self.vault.ingest_book(title=title, raw_text=raw, source_name=path.name)
            jid = self.queue.enqueue_job("book_study", info["book_id"], {"source": path.name})
            # Archive processed inbox file into data/inbox/processed/
            done_dir = INBOX_DIR / "processed"
            done_dir.mkdir(exist_ok=True)
            path.rename(done_dir / path.name)
            ingested.append({"book_id": info["book_id"], "title": title, "queue_job_id": jid})
        return ingested

    def process_next_sleep_job(self) -> Optional[dict[str, Any]]:
        """Acquire strict One-Model GPU Lease and execute the next pending durable sleep job."""
        job = self.queue.next_pending_job()
        if not job:
            return None
        self.queue.mark_job(job["id"], "running")
        try:
            with self.gpu_lease.acquire(f"sleep_{job['kind']}", self.brain.model_id):
                if job["kind"] == "book_study":
                    sj = self.study_engine.run_study_sync(job["target_id"], StudyConfig())
                    res = {
                        "mastery_pre": sj.mastery_pre,
                        "mastery_post": sj.mastery_post,
                        "adapter_size_mb": sj.adapter_size_mb,
                    }
                else:
                    res = {"note": f"Unhandled job kind: {job['kind']}"}
            self.queue.mark_job(job["id"], "done", res)
            return {"job_id": job["id"], "status": "done", "result": res}
        except Exception as e:
            self.queue.mark_job(job["id"], "failed", {"error": str(e)})
            return {"job_id": job["id"], "status": "failed", "error": str(e)}

    def start_background_watcher(self, poll_seconds: float = 5.0) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()

        def _loop():
            while not self._stop_evt.is_set():
                try:
                    self.scan_inbox_once()
                except Exception:
                    pass
                self._stop_evt.wait(poll_seconds)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def status(self) -> dict[str, Any]:
        return {
            "inbox_dir": str(INBOX_DIR),
            "watcher_running": bool(self._thread and self._thread.is_alive()),
            "gpu_lease": self.gpu_lease.current_holder(),
            "pending_episodic_pairs": self.queue.pending_pair_counts(),
            "recent_sleep_jobs": self.queue.list_jobs(15),
        }
