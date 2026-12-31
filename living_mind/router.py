from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import LOBES_DIR
from .vault import STOPWORDS, ExactVault, dequantize_int8


@dataclass
class RouteDecision:
    active_lobes: list[dict[str, Any]]  # [{"book_id", "title", "weight", "score", "reasons"}]
    sleeping_lobes: list[str]
    route_ms: float
    mode: str  # "auto_multi", "auto_single", "base_only", "manual_mix"
    all_candidates: list[dict[str, Any]] = None  # Full per-lobe X-Ray score breakdown
    threshold: float = 0.28

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_lobes": self.active_lobes,
            "sleeping_lobes": self.sleeping_lobes,
            "route_ms": self.route_ms,
            "mode": self.mode,
            "threshold": self.threshold,
            "all_candidates": self.all_candidates or [],
        }


class GuardedLobeRouter:
    """
    Sub-millisecond CPU-only Router for Guarded Book Lobes.
    Runs ONCE per user message (~0.5-3ms, 0 GPU power) to decide:
      - 0 lobes needed -> pure base model (all lobes stay asleep on disk at 0 RAM)
      - 1 lobe needed  -> wake ONLY that book's isolated DoRA/LoRA weights
      - 2+ lobes needed -> wake and blend ONLY those matching lobes via Synapse Mixing
    """

    def __init__(self, vault: ExactVault):
        self.vault = vault

    def available_trained_lobes(self) -> dict[str, dict[str, Any]]:
        trained: dict[str, dict[str, Any]] = {}
        for b in self.vault.list_books():
            adapter_file = LOBES_DIR / b["book_id"] / "adapters" / "adapters.safetensors"
            if adapter_file.exists():
                b["adapter_size_mb"] = round(adapter_file.stat().st_size / (1024 * 1024), 2)
                b["adapter_path"] = str(adapter_file.parent)
                trained[b["book_id"]] = b
        return trained

    def route(
        self,
        query: str,
        manual_weights: dict[str, float] | None = None,
        max_active: int = 2,
        threshold: float = 0.28,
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
            )

        if not trained:
            return RouteDecision(
                active_lobes=[],
                sleeping_lobes=[],
                route_ms=round((time.perf_counter() - t0) * 1000, 2),
                mode="base_only",
            )

        q_low = query.lower()
        q_terms = {
            t for t in re.findall(r"[a-zA-Z0-9':]{3,}", q_low) if t not in STOPWORDS
        }
        q_embs = self.vault.embed_texts([query])
        q_vec = None
        if q_embs is not None:
            v = q_embs[0]
            n = float(np.linalg.norm(v))
            q_vec = v / n if n > 0 else v

        scores: dict[str, float] = {bid: 0.0 for bid in trained}
        title_scores: dict[str, float] = {bid: 0.0 for bid in trained}
        entity_scores: dict[str, float] = {bid: 0.0 for bid in trained}
        semantic_scores: dict[str, float] = {bid: 0.0 for bid in trained}
        reasons: dict[str, list[str]] = {bid: [] for bid in trained}

        with self.vault._conn() as conn:
            # 1. Title direct mention check (IDF-weighted so unique domain words in long titles still win)
            book_title_words: dict[str, list[str]] = {}
            title_df: dict[str, int] = {}
            for bid, info in trained.items():
                tw = [
                    w for w in re.findall(r"[a-zA-Z0-9]{3,}", info["title"].lower())
                    if w not in STOPWORDS
                ]
                book_title_words[bid] = tw
                for w in set(tw):
                    title_df[w] = title_df.get(w, 0) + 1

            for bid, title_words in book_title_words.items():
                hits = [w for w in title_words if w in q_low]
                if hits:
                    t_sc = 0.0
                    for w in set(hits):
                        w_idf = math.log((len(trained) + 1.5) / (title_df.get(w, 1) + 0.5))
                        t_sc += min(0.52, 0.22 * max(0.3, w_idf))
                    t_sc = min(0.95, t_sc + 0.25 * (len(hits) / max(len(title_words), 1)))
                    title_scores[bid] += t_sc
                    scores[bid] += t_sc
                    reasons[bid].append(f"title:{','.join(hits[:3])}")

            # 2. Exact Entity Fingerprint match (how "Jesus" -> Bible or "Vaelor" -> Aethelgard in <0.5ms)
            if q_terms:
                ph = ",".join("?" for _ in q_terms)
                ent_rows = conn.execute(
                    f"SELECT book_id, entity_norm, display_name, freq FROM entities WHERE entity_norm IN ({ph})",
                    list(q_terms),
                ).fetchall()
                # Count how many books contain each entity (IDF across books)
                entity_df: dict[str, int] = {}
                for er in ent_rows:
                    if er["book_id"] in trained:
                        entity_df[er["entity_norm"]] = entity_df.get(er["entity_norm"], 0) + 1

                for er in ent_rows:
                    bid = er["book_id"]
                    if bid not in trained:
                        continue
                    idf = math.log((len(trained) + 1.5) / (entity_df[er["entity_norm"]] + 0.5)) + 0.35
                    tf = math.log1p(er["freq"])
                    is_proper = bool(er["display_name"] and er["display_name"][0].isupper())
                    # Proper nouns (e.g. "Vaelor", "Melchizedek", "Gauss") carry strong weight;
                    # lowercase common nouns (e.g. "field", "charged") are gently capped so massive
                    # books like the Bible don't hijack STEM queries on ordinary English words.
                    if is_proper:
                        boost = min(0.58, 0.22 * idf * min(tf, 3.2))
                    else:
                        boost = min(0.24, 0.09 * idf * min(tf, 2.5))
                    entity_scores[bid] += boost
                    scores[bid] += boost
                    reasons[bid].append(f"entity:{er['display_name']}")

            # 3. Book Semantic Centroid Similarity (catches paraphrases with zero shared words)
            if q_vec is not None:
                c_rows = conn.execute(
                    "SELECT book_id, centroid_int8, centroid_scale FROM books WHERE centroid_int8 IS NOT NULL"
                ).fetchall()
                for cr in c_rows:
                    bid = cr["book_id"]
                    if bid not in trained:
                        continue
                    c_vec = dequantize_int8(cr["centroid_int8"], cr["centroid_scale"])
                    sim = float(np.dot(q_vec, c_vec))
                    if sim > 0.35:
                        sem_boost = (sim - 0.32) * 1.45
                        semantic_scores[bid] += sem_boost
                        scores[bid] += sem_boost
                        reasons[bid].append(f"semantic:{sim:.2f}")

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        selected = [(bid, sc) for bid, sc in ranked if sc >= threshold][:max_active]

        # Only blend a 2nd lobe if it is genuinely relevant (at least 45% as strong as top-1)
        if len(selected) > 1 and selected[1][1] < selected[0][1] * 0.45:
            selected = [selected[0]]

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
