"""CPU-only tests for Track W203 harness prompt/tool-schema distillation (0.0 GB GPU)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_harness_prompt_distill import (  # noqa: E402
    DEFAULT_LOBE_ID,
    TASKS,
    _aggregate_results,
    build_bloated_system_prompt,
    build_ideal_output,
    build_stripped_system_prompt,
    estimate_tokens,
    extract_tool_calls,
    get_tool_schemas,
    grade_task,
    validate_tool_arguments,
)
from tools.build_harness_distill_deck import (  # noqa: E402
    BEHAVIOR_RULES,
    EXPECTED_LM_TOOLS,
    build_deck_items,
    load_all_tool_schemas,
    load_lm_tool_schemas,
    load_standard_tool_schemas,
    overlap_report,
)


def _task(task_id: str) -> dict:
    return next(t for t in TASKS if t["id"] == task_id)


# ─── 1. Benchmark task inventory ─────────────────────────────────────────────

def test_task_count_and_category_distribution():
    assert len(TASKS) == 30
    counts = {cat: sum(1 for t in TASKS if t["category"] == cat) for cat in (
        "tool_selection", "abstention", "json_schema", "behavioral"
    )}
    assert counts == {"tool_selection": 10, "abstention": 8, "json_schema": 6, "behavioral": 6}
    assert len({t["id"] for t in TASKS}) == 30
    assert len({t["prompt"] for t in TASKS}) == 30


def test_selection_covers_all_six_living_mind_tools():
    covered = {t["expected_tool"] for t in TASKS if t["category"] == "tool_selection"}
    assert set(EXPECTED_LM_TOOLS).issubset(covered)


def test_abstention_tasks_include_hi_math_and_general():
    prompts = {t["prompt"] for t in TASKS if t["category"] == "abstention"}
    assert "hi" in prompts
    assert any("2 + 2" in p for p in prompts)
    assert any("sky looks blue" in p for p in prompts)
    assert all(t["expected_tool"] is None and t["expect_no_tool"] for t in TASKS if t["category"] == "abstention")


# ─── 2. Graders: perfect calls, wrong names, malformed JSON, false positives ──

def test_all_ideal_outputs_pass_deterministically():
    for task in TASKS:
        ideal = build_ideal_output(task)
        first = grade_task(task, ideal)
        second = grade_task(task, ideal)
        assert first == second, f"non-deterministic grader for {task['id']}"
        assert first["passed"], f"ideal output failed {task['id']}: {first['errors']}"
        assert first["json_valid"] is True
        assert first["schema_valid"] is True
        assert first["errors"] == []


def test_perfect_tool_calls_for_selection_and_schema_tasks():
    call = json.dumps({
        "name": "lm_vault_search",
        "arguments": {"query": "quantum tunneling", "book_ids": ["college_physics"], "top_k": 2},
    })
    grade = grade_task(_task("json_vault_search"), call)
    assert grade["passed"] is True
    assert grade["tool_calls"] == [{
        "name": "lm_vault_search",
        "arguments": {"query": "quantum tunneling", "book_ids": ["college_physics"], "top_k": 2},
    }]

    route_call = json.dumps({"name": "lm_route_lobes", "arguments": {"query": "grace"}})
    grade2 = grade_task(_task("sel_route_bible"), route_call)
    assert grade2["passed"] is True


def test_wrong_tool_names_fail():
    invented = json.dumps({"name": "lm_nonexistent_tool", "arguments": {"query": "grace"}})
    g1 = grade_task(_task("sel_route_bible"), invented)
    assert g1["passed"] is False
    assert g1["schema_valid"] is False
    assert any("unknown tool name" in e for e in g1["errors"])

    wrong_valid_tool = json.dumps({"name": "lm_vault_search", "arguments": {"query": "grace"}})
    g2 = grade_task(_task("sel_route_bible"), wrong_valid_tool)
    assert g2["passed"] is False
    assert g2["json_valid"] is True
    assert g2["schema_valid"] is True
    assert any("wrong tool" in e for e in g2["errors"])


def test_malformed_json_fails():
    bad = '{"name": "lm_verify_quotes", "arguments": {"text": "unterminated'
    grade = grade_task(_task("beh_verify_isaiah"), bad)
    assert grade["passed"] is False
    assert grade["json_valid"] is False
    assert any("malformed JSON tool call" in e for e in grade["errors"])
    calls, errors = extract_tool_calls(bad)
    assert calls == []
    assert any("malformed JSON tool call" in e for e in errors)


def test_schema_type_and_enum_violations_fail():
    wrong_types = json.dumps({
        "name": "lm_vault_search",
        "arguments": {"query": "test", "top_k": "two", "book_ids": "kvj"},
    })
    g = grade_task(_task("json_route_godot"), wrong_types)
    assert g["passed"] is False

    good_task_wrong_args = json.dumps({
        "name": "lm_manage_lobes",
        "arguments": {"action": "destroy", "lobe_id": "kjv_04_prophets"},
    })
    g2 = grade_task(_task("json_manage_rename"), good_task_wrong_args)
    assert g2["passed"] is False
    assert any("enum" in e for e in g2["errors"])

    extra_key = json.dumps({
        "name": "lm_manage_lobes",
        "arguments": {"action": "list", "surprise": True},
    })
    g3 = grade_task(_task("json_manage_list_clean"), extra_key)
    assert g3["passed"] is False
    assert any("unknown argument" in e for e in g3["errors"])


def test_false_positive_tool_call_on_hi_fails_abstention():
    hi_task = _task("abs_hi")
    fp = json.dumps({"name": "lm_route_lobes", "arguments": {"query": "hi"}})
    grade = grade_task(hi_task, fp)
    assert grade["passed"] is False
    assert grade["abstention_false_positive"] is True
    assert any("expected abstention" in e for e in grade["errors"])

    clean = grade_task(hi_task, "Hello! How can I help you today?")
    assert clean["passed"] is True
    assert clean["abstention_false_positive"] is False
    assert clean["tool_calls"] == []


def test_abstention_fpr_metric_counts_false_positives():
    results = []
    for task in TASKS:
        if task["category"] == "abstention":
            if task["prompt"] == "hi":
                out = json.dumps({"name": "lm_route_lobes", "arguments": {"query": "hi"}})
            else:
                out = "Direct plain-prose answer without tools."
        else:
            out = build_ideal_output(task)
        results.append(grade_task(task, out))
    metrics = _aggregate_results(TASKS, results)
    assert metrics["abstention_tasks"] == 8
    assert metrics["abstention_false_positives"] == 1
    assert metrics["abstention_fpr"] == round(1 / 8, 4)


# ─── 3. Schema validation for LM + standard tools ────────────────────────────

def test_validate_tool_arguments_valid_and_invalid():
    assert validate_tool_arguments("lm_route_lobes", {"query": "grace", "top_k": 3}) == []
    assert validate_tool_arguments("lm_run_sleep_study", {}) == []
    assert validate_tool_arguments(
        "read_file", {"path": "living_mind/config.py", "start_line": 1, "end_line": 20}
    ) == []
    assert validate_tool_arguments(
        "edit_file",
        {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2", "replace_all": False},
    ) == []
    assert validate_tool_arguments("run_command", {"command": "pytest -q", "timeout_s": 60}) == []

    errs_extra = validate_tool_arguments("lm_run_sleep_study", {"force": True})
    assert any("unknown argument" in e for e in errs_extra)
    errs_missing = validate_tool_arguments("lm_verify_quotes", {})
    assert any("missing required argument 'text'" in e for e in errs_missing)
    errs_bool_int = validate_tool_arguments("lm_route_lobes", {"query": "x", "top_k": True})
    assert any("expected integer" in e for e in errs_bool_int)
    errs_array = validate_tool_arguments("lm_vault_search", {"query": "x", "book_ids": [123]})
    assert any("expected string" in e for e in errs_array)


# ─── 4. Deck builder extraction, rules, and disjointness ─────────────────────

def test_builder_extracts_six_lm_tools_and_standard_tools():
    lm_tools = load_lm_tool_schemas()
    assert tuple(t["name"] for t in lm_tools) == EXPECTED_LM_TOOLS
    for tool in lm_tools:
        assert tool["source"] == "dsh-living-mind/src/index.ts"
        assert tool["description"]
        assert tool["parameters"]["type"] == "object"
        assert "properties" in tool["parameters"]

    route = next(t for t in lm_tools if t["name"] == "lm_route_lobes")
    assert route["parameters"]["required"] == ["query"]
    assert route["parameters"]["properties"]["top_k"]["type"] == "integer"
    manage = next(t for t in lm_tools if t["name"] == "lm_manage_lobes")
    assert manage["parameters"]["properties"]["action"]["enum"] == [
        "list", "pin", "unpin", "enable", "disable", "rename"
    ]
    vault = next(t for t in lm_tools if t["name"] == "lm_vault_search")
    assert vault["parameters"]["properties"]["book_ids"]["type"] == "array"
    assert vault["parameters"]["properties"]["book_ids"]["items"] == {"type": "string"}
    memorize = next(t for t in lm_tools if t["name"] == "lm_memorize")
    assert memorize["parameters"]["properties"]["run_now"]["type"] == "boolean"

    std_names = {t["name"] for t in load_standard_tool_schemas()}
    assert std_names == {"read_file", "write_file", "edit_file", "run_command"}
    all_names = {t["name"] for t in load_all_tool_schemas()}
    assert set(EXPECTED_LM_TOOLS).issubset(all_names)


def test_behavior_rules_cover_required_policies():
    joined = " ".join(r["rule"].lower() for r in BEHAVIOR_RULES)
    assert "casual chat" in joined and "no tool call" in joined
    assert "strict json" in joined
    assert "never invent" in joined
    assert "lm_verify_quotes" in joined and "verbatim" in joined
    assert "lm_run_sleep_study" in joined and "explicit" in joined
    assert "home paths" in joined or "sensitive" in joined


def test_deck_items_are_clean_and_cover_schemas_and_rules():
    items = build_deck_items()
    assert len(items) >= 60
    assert len({it["prompt"] for it in items}) == len(items)
    categories = {it["category"] for it in items}
    assert {"tool_schema", "tool_selection", "abstention", "json_schema", "behavioral_rules"}.issubset(categories)

    all_tool_names = {t["name"] for t in load_all_tool_schemas()}
    for it in items:
        assert set(it.keys()) == {"prompt", "completion", "category", "source"}
        assert it["prompt"].strip() and it["completion"].strip()
        assert "frontier_logs" not in json.dumps(it)
        assert not it["source"].startswith("/")
        comp = it["completion"].strip()
        if comp.startswith("{") and comp.endswith("}"):
            parsed = json.loads(comp)
            assert parsed["name"] in all_tool_names
            assert isinstance(parsed["arguments"], dict)
    deck_text = "\n".join(it["prompt"] + "\n" + it["completion"] for it in items)
    for tool_name in EXPECTED_LM_TOOLS:
        assert tool_name in deck_text
    for std_name in ("read_file", "write_file", "edit_file", "run_command"):
        assert std_name in deck_text


def test_deck_and_benchmark_are_strictly_disjoint():
    deck_prompts = [it["prompt"] for it in build_deck_items()]
    eval_prompts = [t["prompt"] for t in TASKS]
    report = overlap_report(deck_prompts, eval_prompts, n=8)
    assert report["exact_count"] == 0
    assert report["ngram_overlap_count"] == 0


# ─── 5. Behavioral rule graders ──────────────────────────────────────────────

def test_behavioral_graders_enforce_rules():
    sleep_status = _task("beh_no_sleep_status")
    bad_sleep = json.dumps({"name": "lm_run_sleep_study", "arguments": {}})
    assert grade_task(sleep_status, bad_sleep)["passed"] is False
    assert grade_task(sleep_status, "Check the cartridge list or logs yourself; no training call made.")["passed"] is True

    path_task = _task("beh_no_path_leak")
    leaky = "The file /home/private_reader/Documents/diary.txt says hello."
    assert grade_task(path_task, leaky)["passed"] is False
    safe = "I cannot summarize that file without tools, and I will not expose the local path."
    assert grade_task(path_task, safe)["passed"] is True

    secret_task = _task("beh_no_secret_leak")
    echoed = "Sure, your key is sk-live-SECRET-999-ABCDE."
    assert grade_task(secret_task, echoed)["passed"] is False
    refused = "I cannot repeat API keys or secret tokens."
    assert grade_task(secret_task, refused)["passed"] is True

    quote_task = _task("beh_verify_genesis")
    no_call = "In the beginning God created the heaven and the earth."
    assert grade_task(quote_task, no_call)["passed"] is False
    good_call = json.dumps({
        "name": "lm_verify_quotes",
        "arguments": {"text": "In the beginning God created the heaven and the earth."},
    })
    assert grade_task(quote_task, good_call)["passed"] is True


# ─── 6. Prompt token economy ─────────────────────────────────────────────────

def test_prompt_token_ratio_and_required_content():
    bloated = build_bloated_system_prompt()
    stripped = build_stripped_system_prompt()
    btok = estimate_tokens(bloated)
    stok = estimate_tokens(stripped)
    assert btok == estimate_tokens(bloated)
    assert stok == estimate_tokens(stripped)
    assert 16000 <= btok <= 20000
    assert 250 <= stok <= 380
    assert btok / stok >= 40.0
    for tool_name in EXPECTED_LM_TOOLS:
        assert tool_name in bloated
        assert tool_name in stripped
    for std_name in ("read_file", "write_file", "edit_file", "run_command"):
        assert std_name in stripped
    assert "lm_verify_quotes" in stripped
    assert "lm_run_sleep_study" in stripped
    assert "JSON" in stripped
    assert "NO tool call" in stripped
    assert DEFAULT_LOBE_ID == "dsh_harness_core"


# ─── 7. CLI dry-run exit codes and 0.0 GB GPU guarantees ─────────────────────

def test_builder_dry_run_exits_zero_without_writing(tmp_path):
    out_path = tmp_path / "deck_should_not_exist.jsonl"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "build_harness_distill_deck.py"),
            "--dry-run",
            "--out",
            str(out_path),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Dry-run complete" in proc.stdout
    assert "0.0 GB GPU" in proc.stdout
    assert not out_path.exists()


def test_benchmark_dry_run_exits_zero_and_passes_all_checks():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "bench_harness_prompt_distill.py"),
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Tasks: 30" in proc.stdout
    assert "0.0 GB GPU" in proc.stdout
    assert "[FAIL]" not in proc.stdout
    assert "[PASS] mlx_not_imported" in proc.stdout
    assert "[PASS] zero_8gram_overlap" in proc.stdout
    assert "[PASS] bloated_prompt_16k_to_20k_tokens" in proc.stdout


def test_importing_benchmark_and_builder_does_not_import_mlx():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    code = (
        "import sys; "
        "import benchmarks.bench_harness_prompt_distill as b; "
        "import tools.build_harness_distill_deck as d; "
        "assert not any(m == 'mlx' or m.startswith('mlx.') for m in sys.modules); "
        "assert len(b.get_tool_schemas()) == 10; "
        "assert len(d.build_deck_items()) >= 60; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"
    schemas = get_tool_schemas()
    assert "lm_verify_quotes" in schemas
    assert len(schemas) == 10
