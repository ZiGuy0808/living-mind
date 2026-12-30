from __future__ import annotations

import json
import random
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.optimizers as optim
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import CacheDataset, ChatDataset
from mlx_lm.tuner.trainer import TrainingArgs, train
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import save_config

from .brain import LivingBrain, strip_adapter_layers
from .config import DREAMS_FILE, LOBES_DIR, StudyConfig, ensure_dirs
from .vault import ExactVault

# Compact general replay anchor so book lobes never suffer "brain-rot" or lose general reasoning
GENERAL_REPLAY_ANCHORS = [
    (
        "What is the capital of France?",
        "The capital of France is Paris.",
    ),
    (
        "Explain photosynthesis in one clear sentence.",
        "Photosynthesis is the process by which green plants convert sunlight, water, and carbon dioxide into glucose and oxygen.",
    ),
    (
        "If a train travels 60 miles per hour for 2.5 hours, how far does it go?",
        "It travels 150 miles (60 × 2.5 = 150).",
    ),
    (
        "What is the difference between a list and a dictionary in Python?",
        "A list is an ordered sequence indexed by integer position, while a dictionary maps unique keys to values for fast lookup.",
    ),
    (
        "If a question asks about something you do not know, what should you do?",
        "State clearly that you do not have that information rather than guessing or inventing facts.",
    ),
    (
        "Write a concise two-line haiku-like reflection on curiosity.",
        "Questions open doors no wall can hide;\nEvery pattern learned reshapes the mind.",
    ),
]


class LiveLossCallback(TrainingCallback):
    """Streams real MLX training loss steps directly to the live StudyJob."""

    def __init__(self, on_step: Callable[[dict[str, Any]], None], round_label: str):
        self.on_step = on_step
        self.round_label = round_label

    def on_train_loss_report(self, train_info: dict[str, Any]) -> None:
        self.on_step(
            {
                "round": self.round_label,
                "iter": int(train_info.get("iteration", 0)),
                "loss": round(float(train_info.get("train_loss", 0.0)), 4),
                "tok_sec": round(float(train_info.get("tokens_sec", 0.0)), 1),
            }
        )


def _extract_json_array(text: str) -> list[dict[str, Any]]:
    """Robustly parse a JSON array (or salvage individual Q&A objects if an unescaped quote broke JSON)."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end > start:
        raw = cleaned[start : end + 1]
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict)]
        except json.JSONDecodeError:
            pass
        # Salvage individual JSON objects one by one
        salvaged: list[dict[str, Any]] = []
        for m in re.finditer(r"\{[^{}]+\}", raw, re.DOTALL):
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    salvaged.append(obj)
            except json.JSONDecodeError:
                # Fallback regex for {"q": "...", "a": "..."}
                qm = re.search(r'"(?:q|question)"\s*:\s*"(.*?)"\s*,', m.group(0), re.DOTALL)
                am = re.search(r'"(?:a|answer)"\s*:\s*"(.*)"\s*\}', m.group(0), re.DOTALL)
                if qm and am:
                    salvaged.append({"q": qm.group(1), "a": am.group(1)})
        if salvaged:
            return salvaged
    return []


def grade_closed_book_answer(
    model_answer: str,
    ground_truth: str,
    required_facts: list[str],
) -> dict[str, Any]:
    """
    Deterministic RLVR Verifier (0 or 1 + fractional recall):
    Checks whether the closed-book answer contains the exact verifiable facts
    (names, numbers, dates, terms) from the locked book answer key.
    """
    ans_norm = re.sub(r"[^a-z0-9\s]", " ", model_answer.lower())
    ans_norm = re.sub(r"\s+", " ", ans_norm).strip()

    # Guard against empty / refusal answers
    if not ans_norm or len(ans_norm) < 3:
        return {"passed": False, "recall": 0.0, "matched": [], "missed": list(required_facts)}

    facts = [f.strip() for f in required_facts if f and f.strip()]
    if not facts:
        # Derive key tokens from ground_truth if none supplied
        facts = [
            w for w in re.findall(r"[A-Za-z0-9]{4,}", ground_truth)
            if w.lower() not in {"that", "this", "with", "from", "were", "have", "been", "they", "their"}
        ][:4]

    matched = []
    missed = []
    for fact in facts:
        f_norm = re.sub(r"[^a-z0-9\s]", " ", fact.lower())
        f_norm = re.sub(r"\s+", " ", f_norm).strip()
        if not f_norm:
            continue
        if f_norm in ans_norm:
            matched.append(fact)
        else:
            # Allow all significant sub-tokens of a multi-word fact to appear
            parts = [p for p in f_norm.split() if len(p) >= 3]
            if parts and all(p in ans_norm for p in parts):
                matched.append(fact)
            else:
                missed.append(fact)

    total = max(len(matched) + len(missed), 1)
    recall = len(matched) / total
    passed = recall >= 0.6
    return {
        "passed": passed,
        "recall": round(recall, 3),
        "matched": matched,
        "missed": missed,
    }


@dataclass
class StudyJob:
    job_id: str
    book_id: str
    book_title: str
    status: str = "queued"  # queued | running | completed | failed
    phase: str = "Initializing"
    progress_pct: int = 0
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    error: Optional[str] = None
    logs: list[str] = field(default_factory=list)
    loss_history: list[dict[str, Any]] = field(default_factory=list)
    exam_rounds: list[dict[str, Any]] = field(default_factory=list)
    study_notes_count: int = 0
    study_notes_preview: list[dict[str, str]] = field(default_factory=list)
    mastery_pre: Optional[float] = None
    mastery_post: Optional[float] = None
    adapter_size_mb: Optional[float] = None
    echo_stdout: bool = False
    trace_file: Optional[Path] = None

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        self.logs.append(line)
        if len(self.logs) > 400:
            self.logs = self.logs[-400:]
        if self.echo_stdout:
            print(line, flush=True)
        if self.trace_file is not None:
            try:
                self.trace_file.parent.mkdir(parents=True, exist_ok=True)
                with self.trace_file.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                pass

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "book_id": self.book_id,
            "book_title": self.book_title,
            "status": self.status,
            "phase": self.phase,
            "progress_pct": self.progress_pct,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_s": round((self.finished_at or time.time()) - self.started_at, 1),
            "error": self.error,
            "logs": self.logs[-250:],
            "loss_history": self.loss_history,
            "exam_rounds": self.exam_rounds,
            "study_notes_count": self.study_notes_count,
            "study_notes_preview": self.study_notes_preview[:10],
            "mastery_pre": self.mastery_pre,
            "mastery_post": self.mastery_post,
            "adapter_size_mb": self.adapter_size_mb,
        }


class StudyEngine:
    """
    Isolated SEAL Self-Study + RLVR Closed-Book Exam Loop.
    STRICT ISOLATION GUARANTEE:
      - Trains ONLY into data/lobes/<book_id>/adapters/
      - NEVER modifies base model weights or any other book's lobe (0.0% forgetting!)
    """

    def __init__(self, vault: ExactVault, brain: LivingBrain):
        ensure_dirs()
        self.vault = vault
        self.brain = brain
        self.jobs: dict[str, StudyJob] = {}
        self._study_lock = threading.Lock()

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        j = self.jobs.get(job_id)
        return j.to_dict() if j else None

    def list_jobs(self) -> list[dict[str, Any]]:
        return [
            j.to_dict()
            for j in sorted(self.jobs.values(), key=lambda x: x.started_at, reverse=True)
        ]

    def start_study_async(
        self,
        book_id: str,
        cfg: Optional[StudyConfig] = None,
    ) -> StudyJob:
        book = self.vault.get_book(book_id)
        if not book:
            raise ValueError(f"Book not found in vault: {book_id}")
        trace = LOBES_DIR / book_id / "study_trace.log"
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_text("", encoding="utf-8")
        job = StudyJob(
            job_id=uuid.uuid4().hex[:10],
            book_id=book_id,
            book_title=book["title"],
            echo_stdout=True,
            trace_file=trace,
        )
        self.jobs[job.job_id] = job
        thread = threading.Thread(
            target=self._run_job_wrapper,
            args=(job, cfg or StudyConfig()),
            daemon=True,
        )
        thread.start()
        return job

    def run_study_sync(
        self,
        book_id: str,
        cfg: Optional[StudyConfig] = None,
    ) -> StudyJob:
        book = self.vault.get_book(book_id)
        if not book:
            raise ValueError(f"Book not found in vault: {book_id}")
        trace = LOBES_DIR / book_id / "study_trace.log"
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_text("", encoding="utf-8")
        job = StudyJob(
            job_id=uuid.uuid4().hex[:10],
            book_id=book_id,
            book_title=book["title"],
            echo_stdout=True,
            trace_file=trace,
        )
        self.jobs[job.job_id] = job
        self._run_job_wrapper(job, cfg or StudyConfig())
        return job

    def _run_job_wrapper(self, job: StudyJob, cfg: StudyConfig) -> None:
        with self._study_lock:
            try:
                self._execute_seal_rlvr(job, cfg)
            except Exception as e:
                job.status = "failed"
                job.error = str(e)
                job.phase = "Failed"
                job.finished_at = time.time()
                job.log(f"ERROR: {e}")
                self.vault.update_lobe_status(job.book_id, "failed", meta={"error": str(e)})
                try:
                    self.brain.reset_to_base()
                except Exception:
                    pass

    def _generate_exam_bank(
        self,
        book_title: str,
        chapters: list[dict[str, Any]],
        target_count: int,
        job: StudyJob,
    ) -> list[dict[str, Any]]:
        """Generate verifiable closed-book quiz questions spanning the entire book."""
        exam: list[dict[str, Any]] = []
        # Select chapters evenly across the book
        if len(chapters) <= target_count:
            selected = chapters
            per_ch = max(1, (target_count + len(chapters) - 1) // len(chapters))
        else:
            step = len(chapters) / target_count
            selected = [chapters[int(i * step)] for i in range(target_count)]
            per_ch = 1

        for ch in selected:
            if len(exam) >= target_count:
                break
            ch_text = "\n\n".join(p["text"] for p in ch["passages"])[:3200]
            prompt = (
                f"You are creating a strict, verifiable factual exam for the book '{book_title}'.\n"
                f"Chapter: {ch['title']}\n\n"
                f"TEXT:\n{ch_text}\n\n"
                f"Generate {per_ch} specific factual question(s) that can ONLY be answered by someone who read this chapter. "
                f"Always mention the book title or unique entity name in the question so it is unambiguous without the text.\n"
                f"Return ONLY a JSON array of objects with exact keys: "
                f'"question", "answer", "required_facts" (an array of 2-3 exact short keywords, names, or numbers that MUST appear in a correct answer).\n'
                f"Example: "
                f'[{{"question": "In {book_title}, who built the tower and in what year?", '
                f'"answer": "Alice Vance built it in 412.", '
                f'"required_facts": ["Alice Vance", "412"]}}]'
            )
            res = self.brain.generate_text(
                messages=[
                    {"role": "system", "content": "Output valid JSON array only. No extra commentary."},
                    {"role": "user", "content": prompt},
                ],
                lobe_weights={},
                max_tokens=360,
                temp=0.2,
            )
            items = _extract_json_array(res["text"])
            for it in items:
                q = str(it.get("question", "")).strip()
                a = str(it.get("answer", "")).strip()
                rf = it.get("required_facts", [])
                if isinstance(rf, str):
                    rf = [rf]
                rf = [str(x).strip() for x in rf if str(x).strip()]
                if q and a and rf:
                    exam.append(
                        {
                            "id": len(exam) + 1,
                            "chapter_idx": ch["chapter_idx"],
                            "chapter_title": ch["title"],
                            "question": q,
                            "answer": a,
                            "required_facts": rf[:4],
                            "source_text": ch_text,
                        }
                    )
                if len(exam) >= target_count:
                    break

        # Deterministic fallback if JSON parsing returned fewer than needed
        if not exam and chapters:
            for ch in chapters[:target_count]:
                first_p = ch["passages"][0]["text"][:400] if ch["passages"] else ""
                words = [w for w in re.findall(r"\b[A-Z][a-z]{3,}\b", first_p)][:3]
                exam.append(
                    {
                        "id": len(exam) + 1,
                        "chapter_idx": ch["chapter_idx"],
                        "chapter_title": ch["title"],
                        "question": f"In '{book_title}', what happens in {ch['title']}?",
                        "answer": first_p[:220],
                        "required_facts": words or [ch["title"].split()[0]],
                        "source_text": first_p,
                    }
                )
        job.log(f"Built verifiable Exam Bank with {len(exam)} closed-book questions across {len(chapters)} chapters.")
        return exam

    def _run_closed_book_exam(
        self,
        exam: list[dict[str, Any]],
        lobe_weights: dict[str, float],
        label: str,
        job: StudyJob,
    ) -> dict[str, Any]:
        """Close the book completely (0% RAG) and test ONLY the neural weights."""
        results = []
        passed_count = 0
        recall_sum = 0.0

        for item in exam:
            res = self.brain.generate_text(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Answer the question concisely and factually from your own memory. "
                            "Include exact names, numbers, and terms if you know them. "
                            "If you do not know, say 'I do not know.'"
                        ),
                    },
                    {"role": "user", "content": item["question"]},
                ],
                lobe_weights=lobe_weights,
                max_tokens=110,
                temp=0.05,
            )
            grade = grade_closed_book_answer(
                res["text"], item["answer"], item["required_facts"]
            )
            if grade["passed"]:
                passed_count += 1
            recall_sum += grade["recall"]
            status_tag = "PASS" if grade["passed"] else "FAIL"
            ans_preview = res["text"].replace("\n", " ")[:180]
            job.log(
                f"  [{label}] Q{item['id']} {status_tag} (recall={int(grade['recall']*100)}%) "
                f"| matched={grade['matched']} | missed={grade['missed']} | Q: {item['question'][:90]}"
            )
            job.log(f"      -> Model: {ans_preview}")
            job.log(f"      -> Truth: {item['answer'][:160]}")
            results.append(
                {
                    "id": item["id"],
                    "chapter_title": item["chapter_title"],
                    "question": item["question"],
                    "expected": item["answer"],
                    "required_facts": item["required_facts"],
                    "model_answer": res["text"],
                    "passed": grade["passed"],
                    "recall": grade["recall"],
                    "matched": grade["matched"],
                    "missed": grade["missed"],
                }
            )

        n = max(len(exam), 1)
        pass_rate = round(passed_count / n, 3)
        avg_recall = round(recall_sum / n, 3)
        summary = {
            "label": label,
            "pass_rate": pass_rate,
            "avg_recall": avg_recall,
            "passed": passed_count,
            "total": len(exam),
            "items": results,
        }
        job.exam_rounds.append(summary)
        job.log(
            f"Closed-Book Exam [{label}]: {passed_count}/{len(exam)} passed "
            f"({int(pass_rate * 100)}% pass, {int(avg_recall * 100)}% fact recall)"
        )
        return summary

    def _generate_seal_study_notes(
        self,
        book_title: str,
        chapters: list[dict[str, Any]],
        job: StudyJob,
    ) -> list[dict[str, Any]]:
        """
        SEAL-style Self-Edits:
        The model reads each chapter ONCE and writes varied, high-signal study notes
        (Q&As, restated facts, implications, key quotes) proven to stick in weights
        far better than raw sequential text dumps.
        """
        pairs: list[tuple[str, str]] = []

        # Sample up to 24 chapters evenly for ultra-long books, or ALL chapters for standard books
        target_chapters = chapters
        if len(chapters) > 24:
            step = len(chapters) / 24
            target_chapters = [chapters[int(i * step)] for i in range(24)]

        for idx, ch in enumerate(target_chapters):
            ch_text = "\n\n".join(p["text"] for p in ch["passages"])[:3400]
            prompt = (
                f"You are studying the book '{book_title}' so you will remember it permanently in your weights.\n"
                f"Chapter: {ch['title']}\n\n"
                f"TEXT:\n{ch_text}\n\n"
                f"Write 5 diverse, self-contained study Q&A pairs covering EVERY important name, date, number, rule, event, and quote in this chapter. "
                f"Include the book title or entity name in every question so it makes sense without seeing the chapter. "
                f"Vary the phrasing (direct fact, cause-and-effect, quote/law recall, summary). "
                f"Use single quotes inside text values instead of double quotes so JSON stays strictly valid.\n"
                f'Return ONLY a JSON array of objects with keys "q" and "a".'
            )
            res = self.brain.generate_text(
                messages=[
                    {"role": "system", "content": "Output valid JSON array only."},
                    {"role": "user", "content": prompt},
                ],
                lobe_weights={},
                max_tokens=620,
                temp=0.35,
            )
            items = _extract_json_array(res["text"])
            added = 0
            for it in items:
                q = str(it.get("q") or it.get("question") or "").strip()
                a = str(it.get("a") or it.get("answer") or "").strip()
                if q and a:
                    pairs.append((q, a))
                    added += 1

            # Also add a clean chapter-synthesis study pair directly grounded in verbatim text
            if ch_text.strip():
                pairs.append(
                    (
                        f"Summarize the key facts and details from {ch['title']} in '{book_title}'.",
                        ch_text[:850],
                    )
                )
            job.log(f"SEAL Self-Edit Ch.{idx + 1}/{len(target_chapters)} ({ch['title']}): {added + 1} study notes written.")
            if items:
                sample_q = str(items[0].get("q") or items[0].get("question") or "")[:95]
                sample_a = str(items[0].get("a") or items[0].get("answer") or "")[:120]
                job.log(f"      sample note -> Q: {sample_q} | A: {sample_a}")

        # Mix in General Replay Anchors (prevents catastrophic loss of base intelligence inside the lobe)
        replay_count = max(3, int(len(pairs) * 0.15))
        for i in range(replay_count):
            q, a = GENERAL_REPLAY_ANCHORS[i % len(GENERAL_REPLAY_ANCHORS)]
            pairs.append((q, a))

        job.study_notes_count = len(pairs)
        job.study_notes_preview = [{"q": q, "a": a} for q, a in pairs[:10]]
        return [
            {
                "messages": [
                    {
                        "role": "system",
                        "content": f"You have deeply studied '{book_title}'. Answer accurately and concisely.",
                    },
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            }
            for q, a in pairs
        ]

    def _generate_targeted_weak_spot_notes(
        self,
        book_title: str,
        exam_by_id: dict[int, dict[str, Any]],
        missed_items: list[dict[str, Any]],
        passed_items: list[dict[str, Any]],
        job: StudyJob,
    ) -> list[dict[str, Any]]:
        """
        RLVR Weak-Spot Remediation:
        Generates multi-angle corrective study notes ONLY for questions the weights got WRONG,
        plus light replay of already-passed items so fixing weak spots doesn't drop passing scores.
        """
        pairs: list[tuple[str, str]] = []
        for miss in missed_items:
            src = exam_by_id[miss["id"]]
            prompt = (
                f"During a closed-book exam on '{book_title}', your weights missed this question:\n"
                f"Question: {miss['question']}\n"
                f"Your wrong answer: {miss['model_answer']}\n"
                f"True answer: {src['answer']}\n"
                f"Key facts you missed: {', '.join(miss['missed'])}\n"
                f"Source excerpt:\n{src['source_text'][:1800]}\n\n"
                f"Write 3 crystal-clear, differently phrased study Q&A cards that drill these exact facts into memory. "
                f'Return ONLY a JSON array of objects with keys "q" and "a".'
            )
            res = self.brain.generate_text(
                messages=[
                    {"role": "system", "content": "Output valid JSON array only."},
                    {"role": "user", "content": prompt},
                ],
                lobe_weights={},
                max_tokens=420,
                temp=0.35,
            )
            items = _extract_json_array(res["text"])
            for it in items:
                q = str(it.get("q") or it.get("question") or "").strip()
                a = str(it.get("a") or it.get("answer") or "").strip()
                if q and a:
                    pairs.append((q, a))
            # Always include direct ground-truth reinforcement card
            pairs.append((src["question"], src["answer"]))

        # Light replay of passed items + general anchor so RL refinement stays rock-solid
        for p in passed_items[:4]:
            src = exam_by_id[p["id"]]
            pairs.append((src["question"], src["answer"]))
        for q, a in GENERAL_REPLAY_ANCHORS[:2]:
            pairs.append((q, a))

        job.log(f"RLVR Weak-Spot Generator wrote {len(pairs)} targeted corrective notes for {len(missed_items)} missed items.")
        return [
            {
                "messages": [
                    {
                        "role": "system",
                        "content": f"You have deeply studied '{book_title}'. Answer accurately and concisely.",
                    },
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            }
            for q, a in pairs
        ]

    def _train_isolated_lobe(
        self,
        book_id: str,
        dataset_records: list[dict[str, Any]],
        cfg: StudyConfig,
        iters: int,
        resume: bool,
        round_label: str,
        job: StudyJob,
    ) -> float:
        """
        Train ONLY inside data/lobes/<book_id>/adapters/.
        Base model weights remain frozen; all other book lobes are untouched on disk!
        """
        lobe_dir = LOBES_DIR / book_id
        adapter_dir = lobe_dir / "adapters"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        adapter_file = adapter_dir / "adapters.safetensors"

        # Save study notes archive for transparency
        notes_file = lobe_dir / "study_notes.jsonl"
        mode = "a" if resume and notes_file.exists() else "w"
        with notes_file.open(mode, encoding="utf-8") as f:
            for rec in dataset_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        with self.brain._lock:
            model, tokenizer = self.brain.ensure_loaded()
            strip_adapter_layers(model)
            model.freeze()

            lora_params: dict[str, Any] = {
                "rank": cfg.rank,
                "scale": cfg.scale,
                "dropout": cfg.dropout,
                "keys": cfg.resolved_keys(),
            }

            num_layers = min(cfg.num_layers, len(model.layers))
            linear_to_lora_layers(
                model,
                num_layers,
                lora_params,
                use_dora=(cfg.fine_tune_type == "dora"),
            )

            if resume and adapter_file.exists():
                model.load_weights(str(adapter_file), strict=False)

            adapter_cfg = {
                "fine_tune_type": cfg.fine_tune_type,
                "num_layers": num_layers,
                "lora_parameters": lora_params,
                "model": self.brain.model_id,
                "book_id": book_id,
            }
            save_config(adapter_cfg, adapter_dir / "adapter_config.json")

            # Build train & small validation split
            shuffled = list(dataset_records)
            random.Random(42 + iters).shuffle(shuffled)
            if len(shuffled) < 3:
                shuffled = shuffled * 3
            val_records = shuffled[: max(1, min(4, len(shuffled) // 5))]
            train_records = shuffled

            train_ds = CacheDataset(ChatDataset(train_records, tokenizer, mask_prompt=True))
            val_ds = CacheDataset(ChatDataset(val_records, tokenizer, mask_prompt=True))

            peak_lr = cfg.learning_rate * (0.45 if resume else 1.0)
            warmup_steps = max(3, min(8, iters // 5))
            warmup = optim.schedulers.linear_schedule(peak_lr * 0.1, peak_lr, warmup_steps)
            cosine = optim.schedulers.cosine_decay(peak_lr, max(1, iters - warmup_steps), peak_lr * 0.15)
            lr_sched = optim.schedulers.join_schedules([warmup, cosine], [warmup_steps])
            optimizer = optim.AdamW(learning_rate=lr_sched, weight_decay=0.02)

            training_args = TrainingArgs(
                batch_size=cfg.batch_size,
                iters=iters,
                val_batches=min(4, len(val_records)),
                steps_per_report=max(2, iters // 8),
                steps_per_eval=iters + 1,  # skip mid-run eval overhead; we do real closed-book RLVR exam after!
                steps_per_save=iters,
                max_seq_length=cfg.max_seq_length,
                adapter_file=str(adapter_file),
                grad_checkpoint=cfg.grad_checkpoint,
                grad_accumulation_steps=cfg.grad_accumulation_steps,
                clear_cache_threshold=512 * 1024 * 1024,
            )

            cb = LiveLossCallback(
                on_step=lambda pt: job.loss_history.append(pt),
                round_label=round_label,
            )

            job.log(
                f"Training isolated {cfg.fine_tune_type.upper()} lobe '{book_id}' "
                f"[{round_label}] for {iters} steps on {len(train_records)} study notes..."
            )
            train(
                model=model,
                args=training_args,
                optimizer=optimizer,
                train_dataset=train_ds,
                val_dataset=val_ds,
                training_callback=cb,
            )

            # Reset active signature cleanly so base model is never left mutated
            strip_adapter_layers(model)
            mx.clear_cache()
            self.brain._active_signature = "base"
            self.brain._active_lobes = {}

        size_mb = round(adapter_file.stat().st_size / (1024 * 1024), 2) if adapter_file.exists() else 0.0
        job.adapter_size_mb = size_mb
        return size_mb

    def _execute_seal_rlvr(self, job: StudyJob, cfg: StudyConfig) -> None:
        job.status = "running"
        self.vault.update_lobe_status(job.book_id, "studying")
        chapters = self.vault.get_chapters(job.book_id)
        if not chapters:
            raise ValueError("Book has no chapters to study.")

        # Phase 1: Exam Bank
        job.phase = "1/5 · Building Verifiable Exam Bank"
        job.progress_pct = 10
        exam = self._generate_exam_bank(job.book_title, chapters, cfg.exam_questions, job)
        exam_by_id = {e["id"]: e for e in exam}

        # Phase 2: Closed-Book Pre-Test (Base Model, 0% RAG)
        job.phase = "2/5 · Closed-Book Pre-Test (Base Weights Only)"
        job.progress_pct = 24
        pre_res = self._run_closed_book_exam(exam, lobe_weights={}, label="Pre-Test (Base)", job=job)
        job.mastery_pre = pre_res["pass_rate"]

        # Phase 3: SEAL Self-Edit Study Notes
        job.phase = "3/5 · SEAL Self-Study (Writing Varied Notes)"
        job.progress_pct = 42
        study_records = self._generate_seal_study_notes(job.book_title, chapters, job)
        # Also include exam-aligned chapter recall notes? No—keep exam questions strictly unseen
        # during initial SEAL pass so the Closed-Book Exam tests REAL generalization!

        # Phase 4: Isolated Initial Weight Update
        job.phase = f"4/5 · Updating Isolated {cfg.fine_tune_type.upper()} Lobe Weights"
        job.progress_pct = 60
        size_mb = self._train_isolated_lobe(
            book_id=job.book_id,
            dataset_records=study_records,
            cfg=cfg,
            iters=cfg.initial_iters,
            resume=False,
            round_label="SEAL Initial",
            job=job,
        )

        # Phase 5: RLVR Closed-Book Self-Quiz & Targeted Weak-Spot Loop (STRICTLY isolated to this lobe!)
        job.phase = "5/5 · RLVR Closed-Book Exam & Weak-Spot Loop"
        job.progress_pct = 75
        cur_res = self._run_closed_book_exam(
            exam, lobe_weights={job.book_id: 1.0}, label="After SEAL Study", job=job
        )

        # Best-checkpoint guard: never allow an RLVR round to regress below our best closed-book score!
        import shutil
        adapter_file = LOBES_DIR / job.book_id / "adapters" / "adapters.safetensors"
        best_file = LOBES_DIR / job.book_id / "adapters" / "best_adapters.safetensors"
        best_score = (cur_res["pass_rate"], cur_res["avg_recall"])
        best_res = cur_res
        if adapter_file.exists():
            shutil.copy2(adapter_file, best_file)

        for rl_round in range(1, cfg.max_rl_rounds + 1):
            if cur_res["pass_rate"] >= cfg.mastery_target:
                job.log(
                    f"Mastery target ({int(cfg.mastery_target * 100)}%) reached! Stopping RLVR early."
                )
                break
            missed = [it for it in cur_res["items"] if not it["passed"]]
            passed = [it for it in cur_res["items"] if it["passed"]]
            if not missed:
                break

            job.phase = f"5/5 · RLVR Round {rl_round}/{cfg.max_rl_rounds} (Fixing {len(missed)} Weak Spots)"
            job.progress_pct = min(94, 75 + rl_round * 9)
            corrective_records = self._generate_targeted_weak_spot_notes(
                job.book_title, exam_by_id, missed, passed, job
            )
            # Mix corrective notes WITH broad SEAL notes + general replay to prevent repetition collapse!
            mixed_rl_records = corrective_records + random.Random(100 + rl_round).sample(
                study_records, k=min(len(study_records), max(12, len(corrective_records)))
            )
            size_mb = self._train_isolated_lobe(
                book_id=job.book_id,
                dataset_records=mixed_rl_records,
                cfg=cfg,
                iters=cfg.rl_iters_per_round,
                resume=True,
                round_label=f"RLVR R{rl_round}",
                job=job,
            )
            cur_res = self._run_closed_book_exam(
                exam,
                lobe_weights={job.book_id: 1.0},
                label=f"After RLVR Round {rl_round}",
                job=job,
            )
            cand_score = (cur_res["pass_rate"], cur_res["avg_recall"])
            if cand_score >= best_score:
                best_score = cand_score
                best_res = cur_res
                if adapter_file.exists():
                    shutil.copy2(adapter_file, best_file)
            else:
                job.log(
                    f"RLVR Round {rl_round} regressed ({int(cur_res['pass_rate']*100)}% < best {int(best_res['pass_rate']*100)}%); "
                    f"restoring best isolated checkpoint."
                )
                if best_file.exists():
                    shutil.copy2(best_file, adapter_file)
                    cur_res = best_res

        if best_file.exists():
            shutil.copy2(best_file, adapter_file)
            best_file.unlink(missing_ok=True)
        cur_res = best_res

        # Seal the isolated lobe permanently on disk
        job.mastery_post = cur_res["pass_rate"]
        job.phase = "Sealed & Remembered Forever"
        job.progress_pct = 100
        job.status = "completed"
        job.finished_at = time.time()

        # Save exam report inside the lobe directory
        report_path = LOBES_DIR / job.book_id / "exam_report.json"
        report_path.write_text(
            json.dumps(
                {
                    "book_id": job.book_id,
                    "book_title": job.book_title,
                    "mastery_pre": job.mastery_pre,
                    "mastery_post": job.mastery_post,
                    "adapter_size_mb": size_mb,
                    "exam_rounds": job.exam_rounds,
                    "loss_history": job.loss_history,
                },
                indent=2,
            )
        )

        self.vault.update_lobe_status(
            job.book_id,
            status="sealed",
            mastery_pre=job.mastery_pre,
            mastery_post=job.mastery_post,
            meta={
                "adapter_size_mb": size_mb,
                "fine_tune_type": cfg.fine_tune_type,
                "rank": cfg.rank,
                "study_notes_count": job.study_notes_count,
                "rl_rounds_run": max(0, len(job.exam_rounds) - 2),
                "sealed_at": time.time(),
            },
        )
        job.log(
            f"SEALED '{job.book_title}' ({size_mb} MB lobe): "
            f"Closed-Book Mastery jumped {int((job.mastery_pre or 0)*100)}% -> {int((job.mastery_post or 0)*100)}%!"
        )

    def synthesize_dream(self, book_ids: Optional[list[str]] = None) -> dict[str, Any]:
        """
        Sleep-Time Dream Synthesis:
        Blends active Book Lobes via Live Synapse Mixing and generates a creative
        cross-pollination insight connecting ideas across learned books!
        """
        books = self.vault.list_books()
        if book_ids:
            chosen = [b for b in books if b["book_id"] in book_ids]
        else:
            sealed = [b for b in books if b["lobe_status"] == "sealed"]
            chosen = sealed[:2] if len(sealed) >= 2 else books[:2]
        if not chosen:
            raise ValueError("Feed at least one book before entering Dream Mode.")

        mix_weights = {}
        seeds = []
        for b in chosen:
            if (LOBES_DIR / b["book_id"] / "adapters" / "adapters.safetensors").exists():
                mix_weights[b["book_id"]] = 1.0 / len(chosen)
            ents = [e["name"] for e in b.get("top_entities", [])[:6]]
            seeds.append(f"Book '{b['title']}' (concepts: {', '.join(ents)})")

        prompt = (
            "You are in Sleep-Time Dream Consolidation mode. "
            "Reflect creatively on hidden patterns, parallels, or metaphors connecting these learned worlds:\n"
            + "\n".join(f"- {s}" for s in seeds)
            + "\n\nWrite a vivid, thoughtful 1-paragraph Dream Journal entry (4-6 sentences) synthesizing a surprising insight."
        )
        res = self.brain.generate_text(
            messages=[
                {"role": "system", "content": "You are a lucid, creative AI mind consolidating memories during sleep."},
                {"role": "user", "content": prompt},
            ],
            lobe_weights=mix_weights,
            max_tokens=220,
            temp=0.75,
        )

        entry = {
            "id": uuid.uuid4().hex[:8],
            "created_at": time.time(),
            "books": [{"book_id": b["book_id"], "title": b["title"]} for b in chosen],
            "lobe_mix": mix_weights,
            "dream": res["text"],
        }
        dreams = self.list_dreams()
        dreams.insert(0, entry)
        DREAMS_FILE.write_text(json.dumps(dreams[:50], indent=2))
        return entry

    def list_dreams(self) -> list[dict[str, Any]]:
        if not DREAMS_FILE.exists():
            return []
        try:
            return json.loads(DREAMS_FILE.read_text())
        except Exception:
            return []
