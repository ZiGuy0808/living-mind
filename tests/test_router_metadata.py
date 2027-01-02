"""CPU-only tests for Track W204 metadata-driven generalized router guards (0.0 GB GPU)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from living_mind import router as router_mod
from living_mind.router import (
    GuardedLobeRouter,
    _passes_domain_guard,
    derive_title_cues,
    load_lobe_metadata,
)


class _ConnWrap:
    def __init__(self, db_path: Path):
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self._conn.commit()
        self._conn.close()
        return False

    def execute(self, *args, **kwargs):
        return self._conn.execute(*args, **kwargs)


class _FakeVault:
    def __init__(
        self,
        db_path: Path,
        books: list[dict],
        domains: dict[str, str] | None = None,
        query_vec: np.ndarray | None = None,
    ):
        self.db_path = db_path
        self._books = [dict(b) for b in books]
        self.query_vec = query_vec
        conn = sqlite3.connect(str(db_path))
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS books (book_id TEXT PRIMARY KEY, domain TEXT);
                CREATE TABLE IF NOT EXISTS entities (
                    book_id TEXT, entity_norm TEXT, display_name TEXT, freq INTEGER
                );
                """
            )
            conn.execute("DELETE FROM books")
            conn.execute("DELETE FROM entities")
            for b in books:
                dom = (domains or {}).get(b["book_id"], b.get("domain", "book"))
                conn.execute("INSERT INTO books(book_id, domain) VALUES (?, ?)", (b["book_id"], dom))
            conn.commit()
        finally:
            conn.close()

    def list_books(self) -> list[dict]:
        return [dict(b) for b in self._books]

    def _conn(self) -> _ConnWrap:
        return _ConnWrap(self.db_path)

    def embed_texts(self, texts: list[str]) -> list[np.ndarray] | None:
        texts = list(texts)
        if self.query_vec is None:
            return None
        if len(texts) == len(router_mod.NULL_CASUAL_PROMPTS):
            null_v = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            return [null_v.copy() for _ in texts]
        return [self.query_vec.copy() for _ in texts]


def _build_router(monkeypatch, tmp_path, specs: list[dict]) -> GuardedLobeRouter:
    lobes_dir = tmp_path / "lobes"
    lobes_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        bid = spec["book_id"]
        ldir = lobes_dir / bid
        adir = ldir / "adapters"
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "adapters.safetensors").write_bytes(b"stub-adapter")
        cfg = spec.get("adapter_config", {"book_id": bid, "fine_tune_type": "lora"})
        cfg = dict(cfg)
        cfg.setdefault("book_id", bid)
        (adir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        if "lobe_meta" in spec:
            (ldir / "lobe_meta.json").write_text(json.dumps(spec["lobe_meta"]), encoding="utf-8")
        protos = np.array(spec.get("protos", [[1.0, 0.0, 0.0, 0.0]]), dtype=np.float32)
        np.savez_compressed(ldir / "router_protos.npz", protos=protos)

    monkeypatch.setattr(router_mod, "LOBES_DIR", lobes_dir)
    qvec = np.array([0.55, 0.0, 0.0, float(np.sqrt(1.0 - 0.55**2))], dtype=np.float32)
    books = [
        {
            "book_id": s["book_id"],
            "title": s["title"],
            "word_count": 5000,
            "lobe_meta": s.get("vault_lobe_meta", {}),
        }
        for s in specs
    ]
    domains = {s["book_id"]: s.get("domain", "book") for s in specs}
    vault = _FakeVault(tmp_path / "vault.db", books, domains=domains, query_vec=qvec)
    return GuardedLobeRouter(vault)


def _candidate(decision, bid: str) -> dict:
    for c in decision.all_candidates or []:
        if c["book_id"] == bid:
            return c
    raise AssertionError(f"candidate {bid} missing from all_candidates")


def test_derive_title_cues_and_metadata_loader(tmp_path):
    cues = derive_title_cues("Campbell Biology", "campbell_biology")
    assert "campbell" in cues and "biology" in cues
    assert derive_title_cues("Dune") == ("dune",)
    assert derive_title_cues("The Book of the Volume", "dune_chronicles") == ("dune", "chronicles")

    ldir = tmp_path / "lobes" / "new_book"
    (ldir / "adapters").mkdir(parents=True)
    (ldir / "adapters" / "adapter_config.json").write_text(
        json.dumps(
            {
                "book_id": "new_book",
                "domain_cues": ["Campbell", "Mitochondria"],
                "exclude_cues": "poem, sonnet",
                "lobe_class": "factual-book",
            }
        ),
        encoding="utf-8",
    )
    (ldir / "lobe_meta.json").write_text(
        json.dumps({"domain_cues": ["biology", "campbell"], "lobe_class": "factual_book"}),
        encoding="utf-8",
    )
    meta = load_lobe_metadata(
        "new_book",
        vault_meta={"exclude_cues": ["limerick"], "title": "Vault Title"},
        lobes_dir=tmp_path / "lobes",
    )
    assert meta["lobe_class"] == "factual_book"
    assert meta["domain_cues"] == ("campbell", "mitochondria", "biology")
    assert meta["exclude_cues"] == ("poem", "sonnet", "limerick")
    assert meta["title"] == "Vault Title"


def test_passes_domain_guard_metadata_precedence():
    # Built-in guard still active when no metadata cues are supplied.
    assert _passes_domain_guard("aaa_structures_blender", "write a blender mesh") is True
    assert _passes_domain_guard("aaa_structures_blender", "hello there") is False

    # Explicit metadata domain_cues take precedence over built-in guard.
    meta = {"domain_cues": ["hello"], "exclude_cues": ["mesh"]}
    assert _passes_domain_guard("aaa_structures_blender", "hello there", meta) is True
    assert _passes_domain_guard("aaa_structures_blender", "hello blender mesh", meta) is False
    assert _passes_domain_guard("brand_new_book", "unrelated prompt", {"domain_cues": ["dune"]}) is False
    assert _passes_domain_guard("brand_new_book", "in dune chapter one", {"domain_cues": ["dune"]}) is True


def test_new_dropped_factual_book_automatically_guarded_by_title_cues(monkeypatch, tmp_path):
    router = _build_router(
        monkeypatch,
        tmp_path,
        [
            {
                "book_id": "dune",
                "title": "Dune",
                "adapter_config": {"book_id": "dune", "lobe_class": "factual_book"},
            }
        ],
    )

    # Unrelated prompt with weak semantic similarity (<0.68) must NOT wake the new book.
    dec_unrelated = router.route(
        "please write a friendly email about weekend gardening plans",
        max_active=3,
        threshold=0.72,
    )
    assert dec_unrelated.active_lobes == []
    assert dec_unrelated.mode == "base_only"
    cand = _candidate(dec_unrelated, "dune")
    assert cand["total_score"] == 0.0
    assert "guard:factual_title_cue_missing" in cand["reasons"]

    # Prompt naming the book's title cue wakes the new book normally.
    dec_title = router.route("in dune who is paul atreides", max_active=3, threshold=0.72)
    assert "dune" in [a["book_id"] for a in dec_title.active_lobes]


def test_adapter_config_domain_and_exclude_cues_guard_new_book(monkeypatch, tmp_path):
    router = _build_router(
        monkeypatch,
        tmp_path,
        [
            {
                "book_id": "campbell_biology",
                "title": "Campbell Biology",
                "adapter_config": {
                    "book_id": "campbell_biology",
                    "lobe_class": "factual_book",
                    "domain_cues": ["campbell", "mitochondria"],
                    "exclude_cues": ["poem", "haiku"],
                },
            }
        ],
    )

    dec_unrelated = router.route(
        "help me refactor a javascript countdown timer",
        max_active=3,
        threshold=0.72,
    )
    assert dec_unrelated.active_lobes == []
    assert "guard:domain_mismatch_suppressed" in _candidate(dec_unrelated, "campbell_biology")["reasons"]

    dec_cue = router.route(
        "explain how mitochondria produce atp energy",
        max_active=3,
        threshold=0.72,
    )
    assert "campbell_biology" in [a["book_id"] for a in dec_cue.active_lobes]
    assert "metadata_domain_cue" in _candidate(dec_cue, "campbell_biology")["reasons"]

    dec_excluded = router.route(
        "write a poem about how mitochondria produce atp",
        max_active=3,
        threshold=0.72,
    )
    assert dec_excluded.active_lobes == []
    assert "guard:domain_mismatch_suppressed" in _candidate(dec_excluded, "campbell_biology")["reasons"]


def test_lobe_meta_json_and_vault_meta_driven_guards(monkeypatch, tmp_path):
    router = _build_router(
        monkeypatch,
        tmp_path,
        [
            {
                "book_id": "sicp",
                "title": "Structure and Interpretation of Computer Programs",
                "domain": "knowledge",
                "adapter_config": {"book_id": "sicp"},
                "lobe_meta": {
                    "lobe_class": "factual_book",
                    "domain_cues": ["scheme", "lambda"],
                    "exclude_cues": ["cooking"],
                },
            },
            {
                "book_id": "selenium_guide",
                "title": "Selenium Reference",
                "domain": "knowledge",
                "adapter_config": {"book_id": "selenium_guide"},
                "vault_lobe_meta": {
                    "lobe_class": "factual_book",
                    "domain_cues": ["selenium"],
                    "exclude_cues": ["toxin"],
                },
            },
        ],
    )

    dec_sicp = router.route("explain lambda calculus notation", max_active=3, threshold=0.72)
    assert "sicp" in [a["book_id"] for a in dec_sicp.active_lobes]
    dec_sicp_excl = router.route(
        "explain lambda calculus in a cooking recipe", max_active=3, threshold=0.72
    )
    assert "sicp" not in [a["book_id"] for a in dec_sicp_excl.active_lobes]

    dec_vault = router.route("describe selenium electron orbitals", max_active=3, threshold=0.72)
    assert "selenium_guide" in [a["book_id"] for a in dec_vault.active_lobes]
    dec_vault_excl = router.route(
        "describe selenium toxin exposure symptoms", max_active=3, threshold=0.72
    )
    assert "selenium_guide" not in [a["book_id"] for a in dec_vault_excl.active_lobes]
