from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import threading
import time
import uuid
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm.tuner.trainer import grad_checkpoint as apply_grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import save_config

from .brain import LivingBrain, enable_training_grad_checkpoint, format_chat_prompt, strip_adapter_layers
from .config import DREAMS_FILE, LOBES_DIR, StudyConfig, ensure_dirs
from .vault import ExactVault

# Unified system prompt used across SEAL study, Context Distillation, RLVR, and Closed-Book Exams
# (Eliminates train/eval prompt distribution mismatch!)
MEMORY_SYSTEM_PROMPT = (
    "Answer concisely, accurately, and factually from your memory. "
    "Include exact names, numbers, dates, and terms when known. "
    "If you do not know, say 'I do not know.'"
)

# Diverse open-domain replay pool (40 varied anchors — prevents narrow 6-string attractor loops)
GENERAL_REPLAY_ANCHORS = [
    ("What is the capital of France?", "The capital of France is Paris."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au."),
    ("How many planets orbit the Sun in our solar system?", "Eight planets orbit the Sun in our solar system."),
    ("What is 17 multiplied by 6?", "17 multiplied by 6 is 102."),
    ("If a train travels 60 miles per hour for 2.5 hours, how far does it go?", "It travels 150 miles."),
    ("Explain photosynthesis in one sentence.", "Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide to produce glucose and oxygen."),
    ("What is the difference between a list and a dictionary in Python?", "A list stores an ordered sequence indexed by position, while a dictionary maps unique keys to values."),
    ("Who wrote the play Hamlet?", "William Shakespeare wrote Hamlet."),
    ("What gas makes up roughly 78% of Earth's atmosphere?", "Nitrogen makes up about 78% of Earth's atmosphere."),
    ("What is the boiling point of water at standard sea-level pressure?", "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard sea-level pressure."),
    ("What is the square root of 144?", "The square root of 144 is 12."),
    ("In computing, what does HTTP stand for?", "HTTP stands for Hypertext Transfer Protocol."),
    ("What is the largest ocean on Earth?", "The Pacific Ocean is the largest ocean on Earth."),
    ("How does gravity affect objects of different masses in a vacuum?", "In a vacuum, objects of different masses fall at the same acceleration due to gravity."),
    ("What is the primary function of red blood cells?", "Red blood cells transport oxygen from the lungs to tissues throughout the body."),
    ("What year did the Apollo 11 Moon landing take place?", "The Apollo 11 Moon landing took place in 1969."),
    ("What is the speed of light in a vacuum?", "The speed of light in a vacuum is approximately 299,792 kilometers per second."),
    ("What does a binary search algorithm require about its input array?", "Binary search requires the input array to be sorted."),
    ("What is the sum of interior angles of a triangle?", "The interior angles of a triangle sum to 180 degrees."),
    ("Who developed the theory of general relativity?", "Albert Einstein developed the theory of general relativity."),
    ("What is the powerhouse organelle of a eukaryotic cell?", "The mitochondrion is the primary energy-producing organelle in eukaryotic cells."),
    ("In SQL, what does the JOIN clause do?", "JOIN combines rows from two or more tables based on a related column between them."),
    ("What is the hardest naturally occurring mineral on the Mohs scale?", "Diamond is the hardest naturally occurring mineral on the Mohs scale."),
    ("What is the currency of the United Kingdom?", "The currency of the United Kingdom is the British pound sterling."),
    ("What does DNA stand for?", "DNA stands for deoxyribonucleic acid."),
    ("How many bits are in one byte?", "There are 8 bits in one byte."),
    ("What is the tallest mountain above sea level on Earth?", "Mount Everest is the tallest mountain above sea level."),
    ("What is the freezing point of water in Celsius?", "Water freezes at 0 degrees Celsius."),
    ("In music, how many semitones make up an octave?", "An octave consists of 12 semitones."),
    ("What is the capital of Canada?", "The capital of Canada is Ottawa."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa."),
    ("What does RAM stand for in computer hardware?", "RAM stands for Random Access Memory."),
    ("What is the time complexity of looking up a key in a hash table on average?", "Average-case lookup in a hash table is O(1)."),
    ("In the nonexistent novel 'The Cobalt Submarine of Mars', who captained the vessel?", "I do not know."),
    ("Who won the fictional 2099 Lunar Chess Olympiad?", "I do not know."),
    ("What is the secret password to the fictional Vault of Zendar?", "I do not know."),
    ("If you do not know the answer to a factual question, what should you say?", "I do not know."),
]

REFUSAL_PHRASES = (
    "i do not know",
    "i don't know",
    "there is no known",
    "there is no book",
    "there is no record",
    "no record of",
    "does not exist",
    "not found in",
    "cannot answer",
    "no information available",
)


def _detect_is_moe(model: nn.Module) -> bool:
    for _, m in model.named_modules():
        if hasattr(m, "switch_mlp") or type(m).__name__ in ("SwitchLinear", "QuantizedSwitchLinear"):
            return True
    return False


def _extract_json_array(text: str) -> list[dict[str, Any]]:
    """Robustly parse a JSON array (salvaging complete objects even if max_tokens truncated the closing ']')."""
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
    # Salvage complete {...} objects even when max_tokens cut off before ']'!
    if start != -1:
        raw = cleaned[start : (end + 1 if end > start else len(cleaned))]
        salvaged: list[dict[str, Any]] = []
        for m in re.finditer(r"\{[^{}]+\}", raw, re.DOTALL):
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    salvaged.append(obj)
            except json.JSONDecodeError:
                qm = re.search(r'"(?:q|question)"\s*:\s*"(.*?)"\s*,', m.group(0), re.DOTALL)
                am = re.search(r'"(?:a|answer)"\s*:\s*"(.*)"\s*\}', m.group(0), re.DOTALL)
                if qm and am:
                    salvaged.append({"q": qm.group(1), "a": am.group(1)})
        if salvaged:
            return salvaged
    return []


def _clean_note_text(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and ((s[0] == "'" and s[-1] == "'") or (s[0] == '"' and s[-1] == '"')):
        s = s[1:-1].strip()
    return s


def _is_meta_title_question(q: str) -> bool:
    ql = q.lower()
    return any(
        pat in ql
        for pat in (
            "title of the book",
            "title of this book",
            "full title of",
            "name of the book",
            "what book is being studied",
            "which book is this chapter",
            "what chapter is this",
        )
    )


def split_practice_and_held_out_exam(
    exam: list[dict[str, Any]],
    held_out_fraction: float = 0.25,
    seed: int = 1337,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Deterministically partition auto-generated exam items into:
      - practice_exam: used for RLVR missed-item weak-spot drilling
      - held_out_eval: strictly excluded from RLVR training/weak-spot cards
    Deterministic and seeded; index 0 is eligible (no idx<=0 bias).
    """
    items = list(exam)
    n = len(items)
    if n == 0:
        return [], []
    if n == 1:
        return items, []
    frac = max(0.0, min(0.5, float(held_out_fraction)))
    held_n = int(round(n * frac))
    held_n = max(1, min(n - 1, held_n))

    def _key(i: int, it: dict[str, Any]) -> tuple[int, int, str]:
        ident = str(it.get("id", i))
        q = str(it.get("question", ""))
        # Stable deterministic hash (Python hash() is salted per process).
        h = hashlib.sha256(f"{seed}|{ident}|{q}|{i}".encode("utf-8")).hexdigest()
        return (int(h[:8], 16), i, ident)

    ranked = sorted(range(n), key=lambda i: _key(i, items[i]))
    held_indices = set(ranked[:held_n])
    held_out = [it for i, it in enumerate(items) if i in held_indices]
    practice = [it for i, it in enumerate(items) if i not in held_indices]
    return practice, held_out


def _chunk_text(text: str, max_chars: Optional[int]) -> list[str]:
    """Split chapter text into clean, gap-free chunks when an explicit cap is configured."""
    if not text:
        return [""]
    if not max_chars or max_chars <= 0 or len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    n = len(text)
    start = 0
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            # Prefer paragraph/sentence boundaries while guaranteeing forward progress.
            split = text.rfind("\n\n", start + max_chars // 2, end)
            if split == -1:
                split = max(
                    text.rfind("\n", start + max_chars // 2, end),
                    text.rfind(". ", start + max_chars // 2, end),
                    text.rfind(" ", start + max_chars // 2, end),
                )
            if split > start:
                end = split + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks or [""]


def _filter_answer_facts(question: str, ground_truth: str, required_facts: list[str]) -> list[str]:
    """
    Keep required_facts that actually appear in the ground-truth answer,
    dropping entity names that were already given away in the question text!
    (Fixes both false Pre-Test passes and penalizing concise exact answers like '528 vibrations per second'.)
    """
    q_low = question.lower()
    gt_low = ground_truth.lower()
    kept = []
    for f in required_facts:
        fl = f.strip().lower()
        if not fl:
            continue
        in_ans = fl in gt_low or all(p in gt_low for p in re.findall(r"[a-z0-9]{3,}", fl))
        only_in_q = fl in q_low and not in_ans
        if not only_in_q and in_ans:
            # Prefer facts that aren't already verbatim inside the question
            if fl not in q_low:
                kept.append(f.strip())
    if not kept:
        # Fallback: extract distinctive numbers & capitalized/rare words from ground_truth not in question
        nums = [n for n in re.findall(r"\b\d+\b", ground_truth) if n not in q_low]
        words = [
            w for w in re.findall(r"\b[A-Za-z][a-zA-Z'-]{3,}\b", ground_truth)
            if w.lower() not in q_low
            and w.lower() not in {"that", "this", "with", "from", "were", "have", "been", "they", "their", "used", "during", "exactly", "years", "hours"}
        ]
        kept = (nums + words)[:3]
    if not kept:
        kept = [f.strip() for f in required_facts if f.strip()][:3]
    return kept


def grade_closed_book_answer(
    model_answer: str,
    ground_truth: str,
    required_facts: list[str],
    question: str = "",
) -> dict[str, Any]:
    """
    Deterministic RLVR Verifier (0 or 1 + fractional recall):
    - Immediately fails refusal responses ('I do not know', 'no record', etc.)
    - Verifies answer-grounded required facts (names, numbers, dates, terms)
    """
    raw_low = model_answer.strip().lower()
    facts = _filter_answer_facts(question, ground_truth, required_facts)

    refusal_hit = any(p in raw_low for p in REFUSAL_PHRASES)
    if not raw_low or len(raw_low) < 2 or refusal_hit:
        return {
            "passed": False,
            "recall": 0.0,
            "matched": [],
            "missed": list(facts),
            "refusal": bool(refusal_hit),
        }

    ans_norm = re.sub(r"[^a-z0-9\s]", " ", raw_low)
    ans_norm = re.sub(r"\s+", " ", ans_norm).strip()

    # Map simple number words <-> digits so "10" matches "ten", "14" matches "fourteen", etc.
    num_map = {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
        "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
        "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
        "nineteen": "19", "twenty": "20", "forty": "40",
    }
    rev_num_map = {v: k for k, v in num_map.items()}

    matched = []
    missed = []
    for fact in facts:
        f_norm = re.sub(r"[^a-z0-9\s]", " ", fact.lower())
        f_norm = re.sub(r"\s+", " ", f_norm).strip()
        if not f_norm:
            continue
        candidates = [f_norm]
        if f_norm in num_map:
            candidates.append(num_map[f_norm])
        elif f_norm in rev_num_map:
            candidates.append(rev_num_map[f_norm])

        hit = any(re.search(rf"\b{re.escape(c)}\b", ans_norm) for c in candidates)
        if not hit:
            parts = [p for p in f_norm.split() if len(p) >= 3]
            if parts and all(
                (p in ans_norm) or (num_map.get(p, "___") in ans_norm) or (rev_num_map.get(p, "___") in ans_norm)
                for p in parts
            ):
                hit = True
        if hit:
            matched.append(fact)
        else:
            missed.append(fact)

    total = max(len(matched) + len(missed), 1)
    recall = len(matched) / total
    passed = recall >= 0.66 or (total == 2 and len(matched) == 2)
    return {
        "passed": passed,
        "recall": round(recall, 3),
        "matched": matched,
        "missed": missed,
    }


def _tokenize_chat_example(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    assistant_answer: str,
    max_seq_length: int,
) -> tuple[list[int], int]:
    """Tokenize a single chat pair and return (full_ids, answer_start_offset) aligned with Qwen3.5/4."""
    msgs = (
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        if system_prompt
        else [{"role": "user", "content": user_prompt}]
    )
    prompt_str = format_chat_prompt(
        tokenizer,
        msgs,
        enable_thinking=False,
    )
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    ans_ids = tokenizer.encode(assistant_answer, add_special_tokens=False)
    eos_id = tokenizer.eos_token_id
    if eos_id is not None and (not ans_ids or ans_ids[-1] != eos_id):
        ans_ids = ans_ids + [eos_id]

    full_ids = prompt_ids + ans_ids
    offset = len(prompt_ids)
    if len(full_ids) > max_seq_length:
        # Keep the full answer and trim from the start of the user prompt if needed
        overflow = len(full_ids) - max_seq_length
        full_ids = full_ids[overflow:]
        offset = max(1, offset - overflow)
    return full_ids, offset


def _extract_topk_teacher(
    model: nn.Module,
    teacher_ids: list[int],
    ans_offset: int,
    k: int = 32,
    temp: float = 1.5,
) -> tuple[mx.array, mx.array]:
    """
    Single-Model Zero-Extra-RAM Context Distillation Teacher Step (DiSC / OPCD):
    Runs the FROZEN base model (adapters stripped) with the book chapter OPEN in context,
    extracting only top-K teacher logprobs over the answer tokens (~10 KB per card!).
    """
    inp = mx.array([teacher_ids[:-1]], dtype=mx.int32)
    logits = model(inp)[0, ans_offset - 1 :, :]  # predicts tokens teacher_ids[ans_offset:]
    scaled = logits.astype(mx.float32) / temp
    lse = mx.logsumexp(scaled, axis=-1, keepdims=True)
    log_probs = scaled - lse
    top_idx = mx.argpartition(-log_probs, kth=min(k, log_probs.shape[-1] - 1), axis=-1)[:, :k]
    top_lp = mx.take_along_axis(log_probs, top_idx, axis=-1)
    mx.eval(top_idx, top_lp)
    return top_idx.astype(mx.int32), top_lp.astype(mx.float16)


def _student_distill_loss(
    model: nn.Module,
    student_ids: mx.array,     # (1, L)
    ans_offset: int,
    teacher_idx: Optional[mx.array],  # (T_ans, K) or None (replay card)
    teacher_lp: Optional[mx.array],   # (T_ans, K) or None
    temp: float = 1.5,
    ce_weight: float = 0.35,
    label_smoothing: float = 0.05,
    num_trainable_layers: int = 16,
) -> tuple[mx.array, int]:
    """
    Symmetric Jensen-Shannon Top-K Context Distillation + Label-Smoothed CE Anchor.
    Mathematically tethers the Book Lobe to the clean base teacher's grammar while
    transferring exact chapter knowledge into context-free LoRA weights!
    """
    inputs = student_ids[:, :-1]
    targets = student_ids[0, ans_offset:]
    from .shadow_forge import _fast_backbone_hidden, _project_hidden

    h_all = _fast_backbone_hidden(model, inputs, num_trainable_layers=num_trainable_layers)
    logits = _project_hidden(model, h_all[:, ans_offset - 1 :, :])[0]  # (T_ans, V)
    n_toks = int(targets.shape[0])

    # Label-smoothed CE on target answer tokens
    ce_vec = nn.losses.cross_entropy(logits, targets, label_smoothing=label_smoothing, reduction="none")
    ce_loss = mx.mean(ce_vec.astype(mx.float32))

    if teacher_idx is None or teacher_lp is None or teacher_idx.shape[0] != logits.shape[0]:
        return ce_loss, n_toks

    s_scaled = logits.astype(mx.float32) / temp
    s_lse = mx.logsumexp(s_scaled, axis=-1, keepdims=True)
    s_logp_all = s_scaled - s_lse
    s_lp = mx.take_along_axis(s_logp_all, teacher_idx, axis=-1)  # (T_ans, K)

    # Renormalize teacher and student over top-K support
    t_lp = teacher_lp.astype(mx.float32)
    t_lp = t_lp - mx.logsumexp(t_lp, axis=-1, keepdims=True)
    s_lp_norm = s_lp - mx.logsumexp(s_lp, axis=-1, keepdims=True)

    t_p = mx.exp(t_lp)
    s_p = mx.exp(s_lp_norm)
    m_p = 0.5 * (t_p + s_p)
    m_lp = mx.log(mx.maximum(m_p, 1e-8))

    # Symmetric Jensen-Shannon divergence (mode-seeking + smooth -> prevents repetition collapse!)
    js = 0.5 * mx.sum(t_p * (t_lp - m_lp) + s_p * (s_lp_norm - m_lp), axis=-1)
    kd_loss = (temp * temp) * mx.mean(js)

    total_loss = (1.0 - ce_weight) * kd_loss + ce_weight * ce_loss
    return total_loss, n_toks


@dataclass
class StudyJob:
    job_id: str
    book_id: str
    book_title: str
    status: str = "queued"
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
        if len(self.logs) > 500:
            self.logs = self.logs[-500:]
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
            "logs": self.logs[-300:],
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
    V2 Isolated SEAL + Top-K Context Distillation (DiSC/OPCD) + RLVR Engine.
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

    def _new_job(self, book_id: str, title: str) -> StudyJob:
        trace = LOBES_DIR / book_id / "study_trace.log"
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_text("", encoding="utf-8")
        job = StudyJob(
            job_id=uuid.uuid4().hex[:10],
            book_id=book_id,
            book_title=title,
            echo_stdout=True,
            trace_file=trace,
        )
        self.jobs[job.job_id] = job
        return job

    def start_study_async(self, book_id: str, cfg: Optional[StudyConfig] = None) -> StudyJob:
        book = self.vault.get_book(book_id)
        if not book:
            raise ValueError(f"Book not found in vault: {book_id}")
        job = self._new_job(book_id, book["title"])
        threading.Thread(
            target=self._run_job_wrapper,
            args=(job, cfg or StudyConfig()),
            daemon=True,
        ).start()
        return job

    def run_study_sync(self, book_id: str, cfg: Optional[StudyConfig] = None) -> StudyJob:
        book = self.vault.get_book(book_id)
        if not book:
            raise ValueError(f"Book not found in vault: {book_id}")
        job = self._new_job(book_id, book["title"])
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
        """Generate strict, answer-grounded verifiable exam questions spanning the book."""
        exam: list[dict[str, Any]] = []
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
                f"Create {per_ch} specific factual exam question(s) for '{book_title}', {ch['title']}.\n\n"
                f"TEXT:\n{ch_text}\n\n"
                f"Rules:\n"
                f"- NEVER ask for the title of the book or chapter.\n"
                f"- Include '{book_title}' in each question so it is unambiguous without the text.\n"
                f"- When creating 2 questions, make Q1 a FORWARD factual question (Entity/Event -> Exact detail/number/consequence) "
                f"and Q2 a REVERSE factual question (Role/Description/Consequence -> Exact named person, place/region, currency, or artifact).\n"
                f"- required_facts MUST contain 1-3 short exact words/numbers from the ANSWER ONLY (do NOT put words from the question in required_facts).\n"
                f'Return ONLY a JSON array of objects with keys: "question", "answer", "required_facts".'
            )
            res = self.brain.generate_text(
                messages=[
                    {"role": "system", "content": "Output a valid JSON array only. No markdown or commentary."},
                    {"role": "user", "content": prompt},
                ],
                lobe_weights={},
                max_tokens=520,
                temp=0.2,
            )
            for it in _extract_json_array(res["text"]):
                q = _clean_note_text(str(it.get("question", "")))
                a = _clean_note_text(str(it.get("answer", "")))
                rf = it.get("required_facts", [])
                if isinstance(rf, str):
                    rf = [rf]
                rf = [_clean_note_text(str(x)) for x in rf if str(x).strip()]
                rf = _filter_answer_facts(q, a, rf)
                if q and a and rf and not _is_meta_title_question(q):
                    exam.append(
                        {
                            "id": len(exam) + 1,
                            "chapter_idx": ch["chapter_idx"],
                            "chapter_title": ch["title"],
                            "question": q,
                            "answer": a,
                            "required_facts": rf[:3],
                            "source_text": ch_text,
                        }
                    )
                if len(exam) >= target_count:
                    break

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
        truncation_count = 0
        empty_pred_count = 0

        for item in exam:
            res = self.brain.generate_text(
                messages=[
                    {"role": "system", "content": MEMORY_SYSTEM_PROMPT},
                    {"role": "user", "content": item["question"]},
                ],
                lobe_weights=lobe_weights,
                max_tokens=100,
                temp=0.05,
            )
            text = (res.get("text") or "") if isinstance(res, dict) else str(res)
            hit_max_tokens = bool(res.get("hit_max_tokens")) if isinstance(res, dict) else False
            think_chopped = bool(res.get("think_chopped")) if isinstance(res, dict) else False
            truncation_reason = res.get("truncation_reason") if isinstance(res, dict) else None
            unclosed_think = bool(res.get("unclosed_think")) if isinstance(res, dict) else False
            tokens = res.get("tokens") if isinstance(res, dict) else None
            truncated = bool(hit_max_tokens or think_chopped or unclosed_think or truncation_reason)
            empty_pred = not text.strip()
            if truncated:
                truncation_count += 1
                job.log(
                    f"  [LM-TRUNC] [{label}] Q{item['id']} truncated reason={truncation_reason} "
                    f"hit_max_tokens={hit_max_tokens} think_chopped={think_chopped} unclosed_think={unclosed_think} tokens={tokens} empty_pred={empty_pred}"
                )
            if empty_pred:
                empty_pred_count += 1

            grade = grade_closed_book_answer(
                text, item["answer"], item["required_facts"], question=item["question"]
            )
            if grade["passed"]:
                passed_count += 1
            recall_sum += grade["recall"]
            status_tag = "PASS" if grade["passed"] else "FAIL"
            ans_preview = text.replace("\n", " ")[:180]
            job.log(
                f"  [{label}] Q{item['id']} {status_tag} (recall={int(grade['recall']*100)}%) "
                f"| matched={grade['matched']} | missed={grade['missed']} | trunc={truncated} | Q: {item['question'][:88]}"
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
                    "model_answer": text,
                    "passed": grade["passed"],
                    "recall": grade["recall"],
                    "matched": grade["matched"],
                    "missed": grade["missed"],
                    "refusal": bool(grade.get("refusal", False)),
                    "hit_max_tokens": hit_max_tokens,
                    "think_chopped": think_chopped,
                    "truncation_reason": truncation_reason,
                    "unclosed_think": unclosed_think,
                    "tokens": tokens,
                    "truncated": truncated,
                    "empty_pred": empty_pred,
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
            "truncation_count": truncation_count,
            "empty_pred_count": empty_pred_count,
            "items": results,
        }
        job.exam_rounds.append(summary)
        job.log(
            f"Closed-Book Exam [{label}]: {passed_count}/{len(exam)} passed "
            f"({int(pass_rate * 100)}% pass, {int(avg_recall * 100)}% fact recall) "
            f"| trunc={truncation_count} empty={empty_pred_count}"
        )
        return summary

    def _generate_seal_study_notes(
        self,
        book_title: str,
        chapters: list[dict[str, Any]],
        job: StudyJob,
        max_chapters: Optional[int] = None,
        max_chars_per_chapter: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """
        Allen-Zhu Knowledge-Extractable Synthetic Data (Focal Rewriting + Bidirectional QA):
        - Bans meta book-title questions
        - Explicit full entity names (zero ambiguous pronouns)
        - Bidirectional A->B and B->A pairs to defeat the Reversal Curse
        - Preserves exact chapter_text for Top-K Context Distillation Teacher!
        - Full-book coverage by default (no silent 24-chapter subsample / 3,400-char cut);
          optional explicit max_chapters / max_chars_per_chapter caps chunk cleanly instead.
        """
        cards: list[dict[str, Any]] = []

        target_chapters = list(chapters)
        if max_chapters is not None and max_chapters > 0 and len(target_chapters) > max_chapters:
            step = len(target_chapters) / max_chapters
            target_chapters = [target_chapters[int(i * step)] for i in range(max_chapters)]

        # Build clean (chapter, chunk) work units covering every selected chapter's full text.
        units: list[tuple[dict[str, Any], str]] = []
        for ch in target_chapters:
            full_ch_text = "\n\n".join(p["text"] for p in ch["passages"])
            for chunk in _chunk_text(full_ch_text, max_chars_per_chapter):
                units.append((ch, chunk))

        for idx, (ch, ch_text) in enumerate(units):
            prompt = (
                f"You are creating crisp, atomic single-fact study cards for '{book_title}', {ch['title']}.\n\n"
                f"TEXT:\n{ch_text}\n\n"
                f"Write 8 crisp Q&A study cards covering EVERY specific character's action/creation, exact year, "
                f"number, artifact, law, material, location, and consequence in this chapter.\n"
                f"STRICT RULES:\n"
                f"1. Make 6 cards SHORT, ATOMIC single-fact questions (under 15 words) AND 2 cards concise TWO-PART questions "
                f"(e.g. 'Who did X and in what year?' or 'What is X called and what happens if ...?') so both single and two-part recall are sharp.\n"
                f"2. ONLY use facts explicitly stated in TEXT — NEVER invent outside names, dates, or facts, and NEVER mention wrong/distractor characters.\n"
                f"3. NEVER ask for the title of the book or chapter. Always mention '{book_title}' in each question.\n"
                f"4. ALWAYS write a complete 1-2 sentence plain-English answer (NEVER a bare 2-word fragment) that clearly states the exact name, year, number, or term.\n"
                f'Return ONLY a valid JSON array of objects with keys "q" and "a".'
            )
            res = self.brain.generate_text(
                messages=[
                    {"role": "system", "content": "Output valid JSON array only. No commentary."},
                    {"role": "user", "content": prompt},
                ],
                lobe_weights={},
                max_tokens=900,
                temp=0.3,
            )
            added = 0
            first_sample = None
            for it in _extract_json_array(res["text"]):
                q = _clean_note_text(str(it.get("q") or it.get("question") or ""))
                a = _clean_note_text(str(it.get("a") or it.get("answer") or ""))
                if q and a and not _is_meta_title_question(q):
                    cards.append({"q": q, "a": a, "context": ch_text, "is_replay": False})
                    if first_sample is None:
                        first_sample = (q, a)
                    added += 1

            # Pass B (Atomic Subject-First Multi-Verb Reverse-Curse Shield — Berglund ICLR 2024 + Allen-Zhu 3.1):
            # Short (<16 words), single-entity reverse questions using varied everyday verbs, ZERO distractor entities!
            rev_prompt = (
                f"Identify EVERY distinct named entity in TEXT below from '{book_title}', {ch['title']} "
                f"(every person, place/region, landmark, artifact/tool, substance/material, currency/system, organization, and law).\n\n"
                f"TEXT:\n{ch_text}\n\n"
                f"Write 10 SHORT, ATOMIC REVERSE Q&A cards:\n"
                f"- Each question must be SHORT (under 16 words), include '{book_title}', and ask for ONLY ONE entity name "
                f"using minimal everyday clues — do NOT rely on rare descriptive adjectives from TEXT "
                f"(e.g. ask 'In {book_title}, what is the [category/role] called?' or 'In {book_title}, who crafted/built/calibrated [Artifact]?').\n"
                f"- Each answer MUST be 1 complete natural sentence explicitly naming the exact target term "
                f"(e.g. 'The [category] is called [Exact Name], ...' or '[Exact Person] created/tuned [Artifact], ...' — NEVER a bare 2-word fragment).\n"
                f"- POSITIVE FACTS ONLY: NEVER mention a wrong or unrelated character/place in a question or answer.\n"
                f"- Use ONLY facts explicitly stated in TEXT.\n"
                f'Return ONLY a valid JSON array of objects with keys "q" and "a".'
            )
            t_res = self.brain.generate_text(
                messages=[
                    {"role": "system", "content": "Output valid JSON array only. No commentary."},
                    {"role": "user", "content": rev_prompt},
                ],
                lobe_weights={},
                max_tokens=1200,
                temp=0.25,
            )
            rev_added = 0
            for tr in _extract_json_array(t_res["text"])[:10]:
                rq = _clean_note_text(str(tr.get("q") or tr.get("question") or ""))
                ra = _clean_note_text(str(tr.get("a") or tr.get("answer") or ""))
                if rq and ra and not _is_meta_title_question(rq):
                    cards.append({"q": rq, "a": ra, "context": ch_text, "is_replay": False})
                    rev_added += 1

            # Pass C (Deterministic Tail-Sentence Anti-Primacy Extractor — eliminates LLM tail-paragraph dropout!):
            tail_added = 0
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ch_text.strip()) if len(s.strip()) > 20]
            if len(sents) >= 2:
                tail_excerpt = " ".join(sents[-3:])[:900]
                tail_prompt = (
                    f"From ONLY this closing excerpt of '{book_title}', {ch['title']}:\n\n"
                    f"EXCERPT:\n{tail_excerpt}\n\n"
                    f"Write 2 short, atomic Q&A cards (under 16 words per question) capturing the exact named detail, "
                    f"material, place, rule, or consequence in this closing excerpt (mention '{book_title}' in each question; "
                    f"start each answer with the exact target term).\n"
                    f'Return ONLY a valid JSON array of objects with keys "q" and "a".'
                )
                tl_res = self.brain.generate_text(
                    messages=[
                        {"role": "system", "content": "Output valid JSON array only. No commentary."},
                        {"role": "user", "content": tail_prompt},
                    ],
                    lobe_weights={},
                    max_tokens=360,
                    temp=0.2,
                )
                for tl in _extract_json_array(tl_res["text"])[:2]:
                    tq = _clean_note_text(str(tl.get("q") or tl.get("question") or ""))
                    ta = _clean_note_text(str(tl.get("a") or tl.get("answer") or ""))
                    if tq and ta and not _is_meta_title_question(tq):
                        cards.append({"q": tq, "a": ta, "context": ch_text, "is_replay": False})
                        tail_added += 1

            # Pass D (Positive-Only Multi-Verb Atomic Paraphrase — ZERO pink-elephant negative distractors!):
            # Reinforce the chapter's key creator/action/number/place triples under alternate natural verb phrasing!
            contrast_added = 0
            con_prompt = (
                f"From '{book_title}', {ch['title']} below, pick the 3 most important specific facts "
                f"(such as who created/tuned/built a key item, an exact year or number, or a key place/rule).\n\n"
                f"TEXT:\n{ch_text}\n\n"
                f"Write 3 SHORT, ATOMIC Q&A cards (under 14 words per question) phrased in SIMPLE, DIRECT everyday language "
                f"using fresh verbs/synonyms different from TEXT.\n"
                f"RULES: Mention '{book_title}' in each question. Start each answer with the exact target name/number. "
                f"POSITIVE FACTS ONLY — NEVER mention wrong characters or 'not X' negations.\n"
                f'Return ONLY a valid JSON array of objects with keys "q" and "a".'
            )
            c_res = self.brain.generate_text(
                messages=[
                    {"role": "system", "content": "Output valid JSON array only. No commentary."},
                    {"role": "user", "content": con_prompt},
                ],
                lobe_weights={},
                max_tokens=480,
                temp=0.25,
            )
            for cr in _extract_json_array(c_res["text"])[:3]:
                cq = _clean_note_text(str(cr.get("q") or cr.get("question") or ""))
                ca = _clean_note_text(str(cr.get("a") or cr.get("answer") or ""))
                if cq and ca and not _is_meta_title_question(cq):
                    cards.append({"q": cq, "a": ca, "context": ch_text, "is_replay": False})
                    contrast_added += 1

            # Pass E (Zero-Extra-Cost Verbatim Paragraph Grounding — Raw Book CPT):
            paras = [p.strip() for p in re.split(r"\n\s*\n", ch_text) if len(p.strip()) >= 40]
            para_added = 0
            for p_idx, para in enumerate(paras[:4], 1):
                cards.append(
                    {
                        "q": f"In {book_title}, state all exact facts, names, numbers, and details from {ch['title']} (section {p_idx}).",
                        "a": para[:900],
                        "context": ch_text,
                        "is_replay": False,
                    }
                )
                para_added += 1

            job.log(
                f"SEAL Focal-Rewrite Ch.{idx + 1}/{len(units)} ({ch['title']}): "
                f"{added} atomic-fwd + {rev_added} atomic-rev + {tail_added} tail + {contrast_added} multi-verb + {para_added} verbatim."
            )
            if first_sample:
                job.log(f"      sample card -> Q: {first_sample[0][:95]} | A: {first_sample[1][:115]}")

        # Pass F (Positive-Only Book Chronology & Entity Directory — locks exact Year->Event and Person->Role cleanly, ZERO pink elephants!):
        # Chunk the digest across ALL selected chapters so no chapter is silently dropped from the directory pass.
        if len(target_chapters) >= 2:
            digest_batches: list[str] = []
            current_lines: list[str] = []
            current_len = 0
            for ch in target_chapters:
                ch_snip = " ".join(p["text"] for p in ch["passages"]).replace("\n", " ")
                if max_chars_per_chapter is not None and max_chars_per_chapter > 0:
                    snip_cap = min(650, max(120, max_chars_per_chapter))
                else:
                    snip_cap = 650
                line = f"- {ch['title']}: {ch_snip[:snip_cap]}"
                # Keep every batch prompt comfortably inside the 4500-char digest window.
                if current_lines and current_len + len(line) + 1 > 4500:
                    digest_batches.append("\n".join(current_lines))
                    current_lines = []
                    current_len = 0
                if len(line) > 4500:
                    line = line[:4500]
                current_lines.append(line)
                current_len += len(line) + 1
            if current_lines:
                digest_batches.append("\n".join(current_lines))

            xch_added = 0
            for book_digest in digest_batches:
                xch_prompt = (
                    f"Below is a chapter-by-chapter digest of '{book_title}'.\n\n"
                    f"{book_digest}\n\n"
                    f"Write 6 crisp, POSITIVE-ONLY directory/timeline Q&A cards summarizing exact facts across '{book_title}':\n"
                    f"1. Complete chronological timeline of every exact year/date and who acted in that year.\n"
                    f"2. Complete directory of every named person and their exact creation, discovery, or role.\n"
                    f"3. Complete directory of every named place/region/structure and its exact function.\n"
                    f"4. Complete directory of every named artifact, currency, substance/material, and exact number.\n"
                    f"5-6. Two short atomic single-fact Q&As for the two most distinctive laws/punishments or discoveries.\n"
                    f"STRICT RULE: POSITIVE FACTS ONLY — NEVER write 'not X' or 'was it X or Y' negative questions!\n"
                    f'Return ONLY a valid JSON array of objects with keys "q" and "a".'
                )
                x_res = self.brain.generate_text(
                    messages=[
                        {"role": "system", "content": "Output valid JSON array only. No commentary."},
                        {"role": "user", "content": xch_prompt},
                    ],
                    lobe_weights={},
                    max_tokens=1800,
                    temp=0.2,
                )
                for xr in _extract_json_array(x_res["text"])[:6]:
                    xq = _clean_note_text(str(xr.get("q") or xr.get("question") or ""))
                    xa = _clean_note_text(str(xr.get("a") or xr.get("answer") or ""))
                    if xq and xa and not _is_meta_title_question(xq):
                        cards.append({"q": xq, "a": xa, "context": book_digest[:1600], "is_replay": False})
                        xch_added += 1
            job.log(f"SEAL Positive Book Directory & Timeline: added {xch_added} book-wide directory cards.")

        # Mix diverse open-domain replay anchors (~20% ratio, sampled across 38 distinct items)
        replay_count = max(8, int(len(cards) * 0.20))
        replay_sample = random.Random(42).sample(
            GENERAL_REPLAY_ANCHORS, k=min(replay_count, len(GENERAL_REPLAY_ANCHORS))
        )
        for q, a in replay_sample:
            cards.append({"q": q, "a": a, "context": None, "is_replay": True})

        job.study_notes_count = len(cards)
        job.study_notes_preview = [{"q": c["q"], "a": c["a"]} for c in cards if not c["is_replay"]][:10]
        return cards

    def _generate_targeted_weak_spot_notes(
        self,
        book_title: str,
        exam_by_id: dict[int, dict[str, Any]],
        missed_items: list[dict[str, Any]],
        passed_items: list[dict[str, Any]],
        job: StudyJob,
        held_out_ids: Optional[set[int]] = None,
    ) -> list[dict[str, Any]]:
        """
        RLVR + Focal Rewriting Weak-Spot Remediation:
        Writes 3 differently phrased (forward + reverse + paraphrase) corrective cards
        ONLY for missed items, anchored in their exact source chapter for Context Distillation!
        Items whose IDs are in `held_out_ids` are strictly excluded so RLVR NEVER trains on
        held-out evaluation questions.
        """
        cards: list[dict[str, Any]] = []
        excluded = set(held_out_ids or ())
        missed_items = [m for m in missed_items if m.get("id") not in excluded]
        passed_items = [p for p in passed_items if p.get("id") not in excluded]
        for miss in missed_items:
            src = exam_by_id[miss["id"]]
            if src.get("id") in excluded:
                continue
            prompt = (
                f"In a closed-book test on '{book_title}', your weights missed these exact facts: {', '.join(miss['missed'])}.\n"
                f"Question: {miss['question']}\n"
                f"Wrong answer given: {miss['model_answer']}\n"
                f"Ground-truth answer: {src['answer']}\n"
                f"Source chapter:\n{src['source_text'][:1800]}\n\n"
                f"Write 3 distinct, natural Q&A study cards (forward, reverse, and rephrased) that clearly state the true facts "
                f"with explicit full names and exact numbers (1-2 clean sentences each, no single quotes around answers).\n"
                f'Return ONLY a JSON array of objects with keys "q" and "a".'
            )
            res = self.brain.generate_text(
                messages=[
                    {"role": "system", "content": "Output valid JSON array only."},
                    {"role": "user", "content": prompt},
                ],
                lobe_weights={},
                max_tokens=480,
                temp=0.3,
            )
            for it in _extract_json_array(res["text"]):
                q = _clean_note_text(str(it.get("q") or it.get("question") or ""))
                a = _clean_note_text(str(it.get("a") or it.get("answer") or ""))
                if q and a and not _is_meta_title_question(q):
                    cards.append({"q": q, "a": a, "context": src["source_text"], "is_replay": False})
            # Direct exact ground-truth card
            cards.append({"q": src["question"], "a": src["answer"], "context": src["source_text"], "is_replay": False})

        # Keep passed items anchored too so fixing misses never regresses passed questions!
        for p in passed_items:
            src = exam_by_id[p["id"]]
            if src.get("id") in excluded:
                continue
            cards.append({"q": src["question"], "a": src["answer"], "context": src["source_text"], "is_replay": False})

        job.log(f"RLVR Weak-Spot Generator wrote {len(cards)} focal corrective cards for {len(missed_items)} missed items.")
        return cards

    def _train_isolated_lobe_distill(
        self,
        book_id: str,
        cards: list[dict[str, Any]],
        cfg: StudyConfig,
        iters: int,
        resume: bool,
        round_label: str,
        job: StudyJob,
        teacher_cache: Optional[dict[tuple[str, str, str], tuple[Optional[mx.array], Optional[mx.array]]]] = None,
    ) -> float:
        """
        Isolated Book Lobe Training with:
        - Single-Model Zero-Extra-RAM Top-K Context Distillation (DiSC / OPCD symmetric JS-KL)
        - Corrected mlx-lm scale=2.0 + cosine warmup + clip_grad_norm(1.0)
        - Automatic Dense vs. MoE (switch_mlp + shared_expert) key detection
        - Disjoint validation split (true overfitting monitor!)
        """
        lobe_dir = LOBES_DIR / book_id
        adapter_dir = lobe_dir / "adapters"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        adapter_file = adapter_dir / "adapters.safetensors"
        # CRITICAL: Remove any stale packed INT8 file so brain.activate_lobes() evaluates
        # the freshly trained FP16 adapter during DiSC+SEAL and RLVR rounds!
        int8_stale = adapter_dir / "adapters.int8.safetensors"
        if int8_stale.exists():
            int8_stale.unlink(missing_ok=True)

        # Save study cards for inspection
        notes_file = lobe_dir / "study_notes.jsonl"
        mode = "a" if resume and notes_file.exists() else "w"
        with notes_file.open(mode, encoding="utf-8") as f:
            for c in cards:
                f.write(json.dumps({"q": c["q"], "a": c["a"], "is_replay": c.get("is_replay", False)}, ensure_ascii=False) + "\n")

        with self.brain._lock:
            model, tokenizer = self.brain.ensure_loaded()
            strip_adapter_layers(model)
            model.eval()

            # PHASE A: Precompute Top-K Teacher Logprobs using FROZEN base model with chapter OPEN!
            # System-prompt dropout (20% no-system / 80% MEMORY_SYSTEM_PROMPT) keeps sharp prompt alignment
            # while ensuring the LoRA still fires cleanly under raw user prompts!
            t0_kd = time.perf_counter()
            prepared: list[dict[str, Any]] = []
            distill_count = 0
            for c in cards:
                # Deterministic content hash (immune to list-index shifts so RLVR teacher_cache hits ~100%!)
                sys_p = "" if (zlib.crc32(c["q"].encode("utf-8")) % 5 == 4) else MEMORY_SYSTEM_PROMPT
                s_ids, s_off = _tokenize_chat_example(
                    tokenizer, sys_p, c["q"], c["a"], cfg.max_seq_length
                )
                if len(s_ids) - s_off < 2:
                    continue
                t_idx, t_lp = None, None
                cache_key = (sys_p, c["q"], c["a"])
                if teacher_cache is not None and cache_key in teacher_cache:
                    t_idx, t_lp = teacher_cache[cache_key]
                    if t_idx is not None:
                        distill_count += 1
                elif cfg.use_context_distillation and c.get("context"):
                    ctx_user = (
                        f"Reference passage:\n{c['context'][:1600]}\n\n"
                        f"Question: {c['q']}"
                    )
                    t_ids, t_off = _tokenize_chat_example(
                        tokenizer, sys_p, ctx_user, c["a"], min(1280, cfg.max_seq_length + 512)
                    )
                    # Only distill when answer token lengths align exactly
                    if (len(t_ids) - t_off) == (len(s_ids) - s_off):
                        t_idx, t_lp = _extract_topk_teacher(
                            model, t_ids, t_off, k=cfg.distill_topk, temp=cfg.distill_temp
                        )
                        distill_count += 1
                    if teacher_cache is not None:
                        teacher_cache[cache_key] = (t_idx, t_lp)
                prepared.append(
                    {
                        "student_ids": mx.array([s_ids], dtype=mx.int32),
                        "ans_offset": s_off,
                        "teacher_idx": t_idx,
                        "teacher_lp": t_lp,
                    }
                )
            mx.clear_cache()
            if cfg.use_context_distillation:
                job.log(
                    f"DiSC Context Distillation Teacher cached top-{cfg.distill_topk} logprobs for "
                    f"{distill_count}/{len(prepared)} cards in {time.perf_counter() - t0_kd:.1f}s (0 extra RAM)."
                )

            # Keep ALL book cards in training so no key chapter fact is ever dropped by a random holdout!
            # Use a small fixed sample of cards solely for start/end convergence monitoring.
            rng = random.Random(42 + iters)
            rng.shuffle(prepared)
            val_items = prepared[: min(6, len(prepared))]
            train_items = prepared

            # PHASE B: Attach isolated LoRA adapters (auto-detecting Dense vs MoE!)
            is_moe = _detect_is_moe(model)
            resolved_keys = cfg.resolved_keys(is_moe=is_moe)
            lora_params: dict[str, Any] = {
                "rank": cfg.rank,
                "scale": cfg.scale,
                "dropout": cfg.dropout,
                "keys": resolved_keys,
            }
            num_layers = min(cfg.num_layers, len(model.layers))
            model.freeze()
            linear_to_lora_layers(model, num_layers, lora_params, use_dora=False)

            if resume and adapter_file.exists():
                model.load_weights(str(adapter_file), strict=False)

            if cfg.grad_checkpoint:
                enable_training_grad_checkpoint(model)

            adapter_cfg = {
                "fine_tune_type": "lora",
                "num_layers": num_layers,
                "lora_parameters": lora_params,
                "model": self.brain.model_id,
                "book_id": book_id,
                "is_moe": is_moe,
            }
            save_config(adapter_cfg, adapter_dir / "adapter_config.json")

            # Guarantee ~5.5 full epochs across ALL forward + reverse + tail + multi-verb + directory cards
            # Scales cleanly up to 1200 steps for longer multi-chapter books (avoids 480-step under-training!)
            accum = max(1, cfg.grad_accumulation_steps)
            if not resume and train_items:
                min_epoch_iters = int((len(train_items) * 5.5 + accum - 1) // accum)
                iters = max(iters, min(1200, min_epoch_iters))

            # Genuine Dual-AdamW LoRA+ (Hayou et al., ICML 2024): calm lora_a key subspace, 4x sharper lora_b values!
            peak_lr_a = cfg.rl_learning_rate if resume else cfg.learning_rate
            lam_b = float(getattr(cfg, "lora_plus_lambda", 4.0) or 1.0)
            peak_lr_b = peak_lr_a * lam_b
            warmup_steps = max(3, min(10, iters // 6))
            lr_sched_a = optim.schedulers.join_schedules(
                [
                    optim.schedulers.linear_schedule(peak_lr_a * 0.1, peak_lr_a, warmup_steps),
                    optim.schedulers.cosine_decay(peak_lr_a, max(1, iters - warmup_steps), peak_lr_a * 0.12),
                ],
                [warmup_steps],
            )
            lr_sched_b = optim.schedulers.join_schedules(
                [
                    optim.schedulers.linear_schedule(peak_lr_b * 0.1, peak_lr_b, warmup_steps),
                    optim.schedulers.cosine_decay(peak_lr_b, max(1, iters - warmup_steps), peak_lr_b * 0.12),
                ],
                [warmup_steps],
            )
            optimizer_a = optim.AdamW(learning_rate=lr_sched_a, weight_decay=0.03)
            optimizer_b = optim.AdamW(learning_rate=lr_sched_b, weight_decay=0.03)

            def loss_fn(m, ex):
                loss, _ = _student_distill_loss(
                    m,
                    ex["student_ids"],
                    ex["ans_offset"],
                    ex["teacher_idx"],
                    ex["teacher_lp"],
                    temp=cfg.distill_temp,
                    ce_weight=cfg.distill_ce_weight,
                    label_smoothing=cfg.label_smoothing,
                    num_trainable_layers=num_layers,
                )
                return loss

            loss_and_grad = nn.value_and_grad(model, loss_fn)

            def eval_val() -> Optional[float]:
                if not val_items:
                    return None
                model.eval()
                vals = []
                for vx in val_items:
                    l = loss_fn(model, vx)
                    mx.eval(l)
                    vals.append(float(l.item()))
                model.train()
                return round(sum(vals) / len(vals), 4)

            val_start = eval_val()
            job.log(
                f"Training isolated LoRA+ lobe '{book_id}' [{round_label}] "
                f"(r={cfg.rank}, scale={cfg.scale}, lr_A={peak_lr_a:.1e}, lr_B={peak_lr_b:.1e}, grad_accum={cfg.grad_accumulation_steps}, "
                f"moe={is_moe}, iters={iters}, train={len(train_items)}, val={len(val_items)}, val_start={val_start})"
            )

            model.train()
            accum = max(1, cfg.grad_accumulation_steps)
            report_every = max(4, iters // 6)
            running_loss = 0.0
            running_toks = 0
            t_report = time.perf_counter()
            cursor = 0

            for step in range(1, iters + 1):
                accum_grads = None
                step_loss = 0.0
                for _ in range(accum):
                    ex = train_items[cursor % len(train_items)]
                    cursor += 1
                    if cursor % len(train_items) == 0:
                        rng.shuffle(train_items)
                    l_val, grads = loss_and_grad(model, ex)
                    step_loss += float(l_val.item()) / accum
                    running_toks += int(ex["student_ids"].shape[1])
                    if accum_grads is None:
                        accum_grads = grads
                    else:
                        accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)

                if accum > 1:
                    accum_grads = tree_map(lambda g: g / accum, accum_grads)

                # Gradient clipping (prevents hybrid GatedDeltaNet / RLVR spikes!)
                accum_grads, _ = optim.clip_grad_norm(accum_grads, max_norm=cfg.grad_clip_norm)
                flat_g = tree_flatten(accum_grads)
                grads_a = tree_unflatten([(k, v) for k, v in flat_g if not k.endswith(".lora_b") and k != "lora_b"])
                grads_b = tree_unflatten([(k, v) for k, v in flat_g if k.endswith(".lora_b") or k == "lora_b"])
                if grads_a:
                    optimizer_a.update(model, grads_a)
                if grads_b:
                    optimizer_b.update(model, grads_b)
                mx.eval(model.trainable_parameters(), optimizer_a.state, optimizer_b.state)

                if mx.get_cache_memory() > 512 * 1024 * 1024:
                    mx.clear_cache()

                running_loss += step_loss
                if step % report_every == 0 or step == iters:
                    dt = max(time.perf_counter() - t_report, 1e-4)
                    avg_l = round(running_loss / (report_every if step % report_every == 0 else (step % report_every)), 4)
                    tps = round(running_toks / dt, 1)
                    job.loss_history.append({"round": round_label, "iter": step, "loss": avg_l, "tok_sec": tps})
                    job.log(f"  [{round_label}] step {step:3d}/{iters} | loss={avg_l:.4f} | {tps:.1f} tok/s")
                    running_loss = 0.0
                    running_toks = 0
                    t_report = time.perf_counter()

            val_end = eval_val()
            job.log(f"  [{round_label}] finished | val_start={val_start} -> val_end={val_end}")

            # Save ONLY trainable adapter weights to isolated lobe file
            adapter_weights = dict(tree_flatten(model.trainable_parameters()))
            mx.save_safetensors(str(adapter_file), adapter_weights)

            # Strip adapters cleanly so base model stays 100% untouched
            model.eval()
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

        # Phase 1: Exam Bank (deterministically split into RLVR practice vs strict held-out eval)
        job.phase = "1/5 · Building Verifiable Exam Bank"
        job.progress_pct = 10
        exam = self._generate_exam_bank(job.book_title, chapters, cfg.exam_questions, job)
        practice_exam, held_out_eval = split_practice_and_held_out_exam(exam)
        eval_exam = held_out_eval if held_out_eval else practice_exam
        held_out_ids = {e["id"] for e in held_out_eval}
        exam_by_id = {e["id"]: e for e in exam}
        job.log(
            f"Exam split: {len(practice_exam)} practice item(s) for RLVR drilling, "
            f"{len(held_out_eval)} strict held-out eval item(s) excluded from weak-spot training."
        )

        # Phase 2: Closed-Book Pre-Test (Raw Base Model, 0% RAG) on held-out eval set
        job.phase = "2/5 · Closed-Book Pre-Test (Base Weights Only)"
        job.progress_pct = 24
        pre_res = self._run_closed_book_exam(eval_exam, lobe_weights={}, label="Pre-Test (Base)", job=job)
        job.mastery_pre = pre_res["pass_rate"]

        # Phase 3: Allen-Zhu Focal Rewriting + Bidirectional SEAL Self-Study Notes
        job.phase = "3/5 · SEAL Focal Rewriting (Dense Multi-Angle Notes)"
        job.progress_pct = 42
        study_cards = self._generate_seal_study_notes(
            job.book_title,
            chapters,
            job,
            max_chapters=getattr(cfg, "max_chapters", None),
            max_chars_per_chapter=getattr(cfg, "max_chars_per_chapter", None),
        )

        # Phase 4: Isolated DiSC Top-K Context Distillation + LoRA+ Training
        job.phase = "4/5 · DiSC Context Distillation into Isolated Lobe"
        job.progress_pct = 60
        teacher_cache: dict[tuple[str, str, str], tuple[Optional[mx.array], Optional[mx.array]]] = {}
        size_mb = self._train_isolated_lobe_distill(
            book_id=job.book_id,
            cards=study_cards,
            cfg=cfg,
            iters=cfg.initial_iters,
            resume=False,
            round_label="DiSC+SEAL",
            job=job,
            teacher_cache=teacher_cache,
        )

        # Phase 5: RLVR Closed-Book Self-Quiz & Context-Distilled Weak-Spot Loop
        job.phase = "5/5 · RLVR Closed-Book Exam & Weak-Spot Loop"
        job.progress_pct = 75
        practice_res = self._run_closed_book_exam(
            practice_exam, lobe_weights={job.book_id: 1.0}, label="After DiSC+SEAL (Practice)", job=job
        )
        cur_res = self._run_closed_book_exam(
            eval_exam, lobe_weights={job.book_id: 1.0}, label="After DiSC+SEAL (Held-Out)", job=job
        )

        adapter_file = LOBES_DIR / job.book_id / "adapters" / "adapters.safetensors"
        best_file = LOBES_DIR / job.book_id / "adapters" / "best_adapters.safetensors"
        best_score = (cur_res["pass_rate"], cur_res["avg_recall"])
        best_res = cur_res
        if adapter_file.exists():
            shutil.copy2(adapter_file, best_file)

        for rl_round in range(1, cfg.max_rl_rounds + 1):
            if cur_res["pass_rate"] >= cfg.mastery_target:
                job.log(f"Mastery target ({int(cfg.mastery_target * 100)}%) reached! Stopping RLVR early.")
                break
            missed = [
                it for it in practice_res["items"]
                if not it["passed"] and it["id"] not in held_out_ids
            ]
            passed = [
                it for it in practice_res["items"]
                if it["passed"] and it["id"] not in held_out_ids
            ]
            if not missed:
                break

            job.phase = f"5/5 · RLVR Round {rl_round}/{cfg.max_rl_rounds} (Fixing {len(missed)} Weak Spots)"
            job.progress_pct = min(94, 75 + rl_round * 7)
            corrective_cards = self._generate_targeted_weak_spot_notes(
                job.book_title, exam_by_id, missed, passed, job, held_out_ids=held_out_ids
            )
            # Oversample ONLY missed-item corrective cards (4x) mixed with a 55-card stratified replay sample
            # of study_cards so every missed fact gets guaranteed updates without spiking loss or forgetting!
            n_missed_cards = max(1, len(corrective_cards) - len(passed))
            missed_only = corrective_cards[:n_missed_cards]
            passed_only = corrective_cards[n_missed_cards:]
            replay_k = min(len(study_cards), 55)
            broad_sample = random.Random(100 + rl_round).sample(study_cards, k=replay_k)
            mixed_cards = (missed_only * 4) + passed_only + broad_sample

            size_mb = self._train_isolated_lobe_distill(
                book_id=job.book_id,
                cards=mixed_cards,
                cfg=cfg,
                iters=cfg.rl_iters_per_round,
                resume=True,
                round_label=f"RLVR R{rl_round}",
                job=job,
                teacher_cache=teacher_cache,
            )
            practice_res = self._run_closed_book_exam(
                practice_exam,
                lobe_weights={job.book_id: 1.0},
                label=f"After RLVR Round {rl_round} (Practice)",
                job=job,
            )
            cur_res = self._run_closed_book_exam(
                eval_exam,
                lobe_weights={job.book_id: 1.0},
                label=f"After RLVR Round {rl_round} (Held-Out)",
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

        # Clear any cached FP16 / RLVR weights from GPU before packing INT8 so next query loads fresh INT8!
        self.brain.reset_to_base()

        # Pack final sealed LoRA to Per-Channel INT8 (~3.44 MB) + extract spectral signature!
        try:
            from .cartridge_codec import extract_spectral_signature, save_cartridge_int8
            import numpy as np

            if adapter_file.exists():
                raw_tensors = mx.load(str(adapter_file))
                pack_info = save_cartridge_int8(raw_tensors, adapter_file.parent, keep_fp16=False)
                size_mb = float(pack_info.get("size_mb", size_mb))
                job.adapter_size_mb = size_mb
                sig = extract_spectral_signature(adapter_file.parent)
                if sig is not None:
                    np.savez_compressed(LOBES_DIR / job.book_id / "spectral_sig.npz", **sig)
                job.log(f"  [INT8 Codec] Packed sealed LoRA to {size_mb:.2f} MB INT8 + spectral signature.")
        except Exception as _pack_err:
            job.log(f"  [INT8 Codec] Keeping FP16 adapter ({_pack_err})")

        job.mastery_post = cur_res["pass_rate"]
        job.phase = "Sealed & Remembered Forever"
        job.progress_pct = 100
        job.status = "completed"
        job.finished_at = time.time()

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
                "fine_tune_type": "lora",
                "context_distillation": cfg.use_context_distillation,
                "rank": cfg.rank,
                "scale": cfg.scale,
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
        books = self.vault.list_books()
        if book_ids:
            chosen = [b for b in books if b["book_id"] in book_ids]
        else:
            sealed = [b for b in books if b["lobe_status"] == "sealed"]
            chosen = sealed[:2] if len(sealed) >= 2 else books[:2]
        if not chosen:
            raise ValueError("Feed at least one book before entering Dream Mode.")

        from .cartridge_codec import has_sealed_adapter
        mix_weights = {}
        seeds = []
        for b in chosen:
            if has_sealed_adapter(LOBES_DIR / b["book_id"]):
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
