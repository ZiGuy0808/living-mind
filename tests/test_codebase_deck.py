"""CPU-only tests for the codebase active-recall study deck builder (0.0 GB GPU)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

# Make the repository importable even when invoked without PYTHONPATH.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Existing router/gateway tests need the shared read-only data dir when
# LIVING_MIND_DATA is unset (this worktree has no local data_qwen4 copy).
_SHARED_QWEN4 = Path(
    "/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_qwen4"
)
if not os.environ.get("LIVING_MIND_DATA") and (_SHARED_QWEN4 / "lobes").is_dir():
    os.environ["LIVING_MIND_DATA"] = str(_SHARED_QWEN4)

import pytest

from tools.build_codebase_deck import (
    AntiLeakFilter,
    DEFAULT_REPO_ROOT,
    build_deck,
    load_benchmark_questions,
    normalize_text,
)

SCRIPT_PATH = REPO_ROOT / "tools" / "build_codebase_deck.py"


@pytest.fixture(scope="module")
def deck() -> dict:
    return build_deck(DEFAULT_REPO_ROOT)


def _cards_text(cards: list[dict]) -> str:
    return "\n".join(
        f"{c['prompt']} {c['completion']} {c['category']} {c['source_file']}"
        for c in cards
    )


def _tool_ngrams(text: str, n: int = 10) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def test_ast_extraction_on_living_mind(deck):
    cards = deck["cards"]
    assert deck["files_analyzed"] > 0
    assert any(c["source_file"] == "living_mind/vault.py" for c in cards)

    # Known public classes and functions extracted from living_mind/ AST.
    class_checks = {
        "ExactVault": "living_mind/vault.py",
        "GuardedLobeRouter": "living_mind/router.py",
        "ShadowBuildForge": "living_mind/shadow_forge.py",
        "IQSocietyEngine": "living_mind/iq_engine.py",
        "OneModelGPULease": "living_mind/gpu_lease.py",
    }
    for name, path in class_checks.items():
        prompt = f"Which repository file defines the public class `{name}`?"
        matches = [c for c in cards if c["prompt"] == prompt]
        assert matches, f"missing ownership card for {name}"
        assert matches[0]["completion"] == path
        assert matches[0]["category"] == "public_class"

    function_checks = {
        "save_cartridge_int8": "living_mind/cartridge_codec.py",
        "load_cartridge_tensors": "living_mind/cartridge_codec.py",
        "classify_lobe": "living_mind/execution_trace.py",
        "choose_execution_mode": "living_mind/execution_trace.py",
        "compress_lobes_knots_svd": "living_mind/daemon.py",
    }
    for name, path in function_checks.items():
        prompt = f"Which repository file defines the public function `{name}`?"
        matches = [c for c in cards if c["prompt"] == prompt]
        assert matches, f"missing ownership card for {name}"
        assert matches[0]["completion"] == path
        assert matches[0]["category"] == "public_function"

    # Key constants, ports, and cross-module import edges.
    assert any(
        c["source_file"] == "living_mind/cartridge_codec.py"
        and "ANCHOR_LAYERS_QWEN4" in c["prompt"]
        and "(27, 31, 33, 35)" in c["completion"]
        for c in cards
    )
    for port in ("8787", "8788", "8791"):
        assert any(c["category"] == "port" and port in c["completion"] for c in cards)
    assert any(
        c["source_file"] == "living_mind/server.py"
        and c["category"] == "cross_module_import"
        and "living_mind/vault.py" in c["completion"]
        for c in cards
    )

    # FastAPI endpoints from @app.get / @app.post decorators.
    server_text = _cards_text([c for c in cards if c["source_file"] == "living_mind/server.py"])
    for endpoint in ("GET /api/health", "POST /api/books/upload", "POST /api/chat"):
        assert endpoint in server_text, f"missing endpoint {endpoint}"
    assert "upload_book" in server_text


def test_bidirectional_card_format_and_uniqueness(deck):
    cards = deck["cards"]
    assert len(cards) == deck["cards_kept"]
    assert len(cards) > 100
    required = {"prompt", "completion", "category", "source_file"}
    prompts: list[str] = []
    for card in cards:
        assert set(card.keys()) == required
        assert all(isinstance(card[k], str) and card[k].strip() for k in required)
        assert "\n" not in card["prompt"] and "\n" not in card["completion"]
        assert (DEFAULT_REPO_ROOT / card["source_file"]).is_file()
        prompts.append(normalize_text(card["prompt"]))
    assert len(set(prompts)) == len(cards), "deck prompts must be unique"

    # Explicit forward + reverse pairs exist for ownership, signatures, endpoints.
    by_prompt = {c["prompt"]: c for c in cards}
    fwd_class = by_prompt["Which repository file defines the public class `ExactVault`?"]
    rev_class = by_prompt["Which public class in `living_mind/vault.py` has the signature `class ExactVault`?"]
    assert fwd_class["completion"] == "living_mind/vault.py"
    assert rev_class["completion"] == "ExactVault"

    fwd_fn = by_prompt["Which repository file defines the public function `classify_lobe`?"]
    rev_fn = by_prompt["Which public function in `living_mind/execution_trace.py` has the signature `def classify_lobe(lobe_id: str, title: str='', lobes_dir: Path=LOBES_DIR)`?"]
    assert fwd_fn["completion"] == "living_mind/execution_trace.py"
    assert rev_fn["completion"] == "classify_lobe"

    fwd_mod = by_prompt["What is the documented responsibility or role of `living_mind/vault.py`?"]
    rev_mod = [
        c
        for c in cards
        if c["category"] == "module_responsibility"
        and c["completion"] == "living_mind/vault.py"
        and c["prompt"].startswith("Which repository file has this responsibility:")
    ]
    assert fwd_mod["completion"]
    assert rev_mod

    # Endpoint forward/reverse pair.
    ep_fwd = [
        c
        for c in cards
        if c["source_file"] == "living_mind/server.py"
        and c["prompt"].startswith("Which HTTP endpoint(s) does the handler `upload_book`")
    ]
    ep_rev = by_prompt["Which handler in `living_mind/server.py` serves the POST `/api/books/upload` HTTP endpoint?"]
    assert ep_fwd and "POST /api/books/upload" in ep_fwd[0]["completion"]
    assert ep_rev["completion"] == "upload_book"

    # CLI/shell forward cards include flags and ports.
    shell_cards = _cards_text([c for c in cards if c["source_file"] == "start.sh"])
    for flag in ("--gateway", "--all", "--status", "--stop"):
        assert flag in shell_cards
    assert "8787" in shell_cards and "8791" in shell_cards


def test_zero_benchmark_leak_and_anti_leak_filter(deck):
    bench_file = DEFAULT_REPO_ROOT / "benchmarks" / "bench_codebase_arch.py"
    questions = load_benchmark_questions(bench_file)
    assert len(questions) == 30

    q_ngrams: set[tuple[str, ...]] = set()
    q_norm: list[str] = []
    for q in questions:
        q_ngrams |= _tool_ngrams(q)
        q_norm.append(normalize_text(q))

    cards = deck["cards"]
    assert deck["benchmark_questions_loaded"] == 30
    # Final deck has zero >=10-gram overlap and zero normalized prompt match.
    for card in cards:
        combined = f"{card['prompt']} {card['completion']}"
        assert not (_tool_ngrams(combined) & q_ngrams), f"n-gram leak: {card}"
        np = normalize_text(card["prompt"])
        for qn in q_norm:
            assert np != qn and qn not in np, f"normalized prompt leak: {card}"
    assert deck["cards_filtered_overlap"] == 0

    # Synthetic leak probes are rejected by the filter itself.
    q = questions[0]
    words = q.split()
    card_exact = {
        "prompt": q,
        "completion": "n/a",
        "category": "test",
        "source_file": "x.py",
    }
    card_ngram = {
        "prompt": "Recall this fact",
        "completion": " ".join(words[:12]),
        "category": "test",
        "source_file": "x.py",
    }
    card_safe = {
        "prompt": "Which module owns the example widget?",
        "completion": "example/widget.py",
        "category": "test",
        "source_file": "example/widget.py",
    }
    filtered = AntiLeakFilter(questions)
    kept, rejected = filtered.filter_cards([card_exact, card_ngram, card_safe])
    assert rejected == 2
    assert kept == [card_safe]


def test_excluded_paths_not_in_deck(deck):
    cards = deck["cards"]
    blob = _cards_text(cards).lower()
    assert "frontier_logs" not in blob
    assert "bench_codebase_arch.py" not in blob
    for card in cards:
        src = card["source_file"]
        assert not src.startswith("data")
        assert "/data" not in src
        assert not src.startswith("swarm/")
        assert src != "benchmarks/bench_codebase_arch.py"
        assert "frontier_logs" not in src
    assert deck["cards_filtered_sensitive"] >= 0


def test_dry_run_cli_exit_zero_and_no_write(tmp_path):
    out_path = tmp_path / "never_written.jsonl"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--repo-path",
            str(REPO_ROOT),
            "--out",
            str(out_path),
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert not out_path.exists(), "--dry-run must not write files"
    summary = json.loads(proc.stdout)
    assert summary["dry_run"] is True
    assert summary["out"] is None
    assert summary["benchmark_questions_loaded"] == 30
    assert summary["cards_filtered_overlap"] >= 0
    assert summary["cards_kept"] == summary["cards_after_anti_leak"]
    assert summary["cards_kept"] + summary["cards_filtered_overlap"] == summary["cards_generated"]
    assert summary["cards_kept"] > 0
    assert "frontier_logs" not in proc.stdout.lower()
    assert "bench_codebase_arch.py" not in proc.stdout.lower()


def test_max_cards_and_jsonl_output(tmp_path):
    limited = build_deck(DEFAULT_REPO_ROOT, max_cards=25)
    assert limited["cards_kept"] == 25
    assert len(limited["cards"]) == 25
    assert limited["cards_after_anti_leak"] >= 25
    # Balanced ordering should retain more than one category with a small cap.
    assert len(Counter(c["category"] for c in limited["cards"])) > 1

    out_path = tmp_path / "deck.jsonl"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--repo-path",
            str(REPO_ROOT),
            "--out",
            str(out_path),
            "--max-cards",
            "30",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_path.is_file()
    lines = [line for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 30
    parsed = [json.loads(line) for line in lines]
    assert all(
        set(card.keys()) == {"prompt", "completion", "category", "source_file"}
        for card in parsed
    )


def test_custom_polyglot_repo_extraction(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "beta.py").write_text(
        '"""Beta helpers module."""\n\n\ndef baz(x):\n    """Compute baz value."""\n    return x + 1\n',
        encoding="utf-8",
    )
    (pkg / "alpha.py").write_text(
        '"""Alpha module owns routing helpers."""\n'
        "import os\n"
        "from fastapi import FastAPI\n"
        "from .beta import baz\n\n"
        "app = FastAPI()\n"
        "MAX_ITEMS = 7\n"
        "ALPHA_PORT_DEFAULT = 9001\n\n"
        "@app.get('/ping')\n"
        "def ping():\n"
        '    """Reply pong."""\n'
        '    return {"pong": baz(1)}\n\n'
        "def read_port():\n"
        '    return os.getenv("ALPHA_PORT", "9001")\n\n'
        "if __name__ == '__main__':\n"
        "    ping()\n",
        encoding="utf-8",
    )
    web = tmp_path / "web"
    web.mkdir()
    (web / "util.js").write_text("export function helper() { return 2; }\n", encoding="utf-8")
    (web / "app.js").write_text(
        "// Web client widget module\n"
        "import { helper } from './util.js';\n"
        "export class WidgetClient {}\n"
        "export function initWidget() { return helper(); }\n"
        "const PORT = 9100;\n"
        "app.post('/api/widget', initWidget);\n",
        encoding="utf-8",
    )
    (tmp_path / "run.sh").write_text(
        "#!/usr/bin/env bash\n"
        "# Fixture shell launcher\n"
        'PORT="9200"\n'
        'case "$1" in\n'
        "  --dry) MODE=dry ;;\n"
        "  --serve) MODE=serve ;;\n"
        "esac\n",
        encoding="utf-8",
    )

    result = build_deck(tmp_path)
    cards = result["cards"]
    blob = _cards_text(cards)
    assert result["benchmark_questions_loaded"] == 0
    assert any(c["source_file"] == "pkg/alpha.py" for c in cards)
    assert "Which repository file defines the public class `WidgetClient`?" in blob or any(
        c["prompt"] == "Which repository file defines the public class `WidgetClient`?"
        and c["completion"] == "web/app.js"
        for c in cards
    )
    for needle in (
        "Alpha module owns routing helpers.",
        "MAX_ITEMS",
        "GET /ping",
        "ALPHA_PORT",
        "9001",
        "run.sh",
        "--dry",
        "9200",
        "pkg/beta.py",
        "initWidget",
        "POST /api/widget",
    ):
        assert needle in blob, f"missing extracted fact: {needle}"
    # Bidirectional reverse cards exist for the custom repo too.
    assert any(
        c["prompt"].startswith("Which public class in `web/app.js`")
        and c["completion"] == "WidgetClient"
        for c in cards
    )
    assert any(
        c["category"] == "cross_module_import"
        and c["source_file"] == "pkg/alpha.py"
        and "pkg/beta.py" in c["completion"]
        for c in cards
    )
    for card in cards:
        assert (tmp_path / card["source_file"]).is_file()
