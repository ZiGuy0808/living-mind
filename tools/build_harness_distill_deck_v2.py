#!/usr/bin/env python3
"""
Build a hardened Context Distillation JSONL study deck v2 for `dsh_harness_core`.

W402 goals (CPU only, 0.0 GB GPU):
- ~550 diverse, high-signal examples.
- STRICT 4-gram == 0 overlap against ALL prompts in benchmarks/bench_harness_prompt_distill.py
  (built-in verification check fails on any leak).
- Balanced composition:
    40% positive tool calls (all Living Mind / DSH tools) in native Qwen 4 XML tool-call format
    35% minimal contrastive abstention pairs (1 trigger + 4 non-calls per action case)
    15% abstract policy refusals (30+ randomized synthetic restricted paths/secrets; NO path/secret echo)
    10% general casual chat / non-tool anchor
- Native Qwen 4 XML tool-call output format, parseable by W302 extract_tool_calls().

Usage:
  python tools/build_harness_distill_deck_v2.py --dry-run
  python tools/build_harness_distill_deck_v2.py --output data/harness_distill/harness_distill_deck_v2.jsonl
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_PATH = REPO_ROOT / "benchmarks" / "bench_harness_prompt_distill.py"
DSH_INDEX_PATH = REPO_ROOT / "dsh-living-mind" / "src" / "index.ts"
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "harness_distill" / "harness_distill_deck_v2.jsonl"

EXPECTED_LM_TOOLS = (
    "lm_route_lobes",
    "lm_vault_search",
    "lm_verify_quotes",
    "lm_memorize",
    "lm_manage_lobes",
    "lm_run_sleep_study",
)

_WORD_RE = re.compile(r"[a-z0-9]+")

# ─── Helpers ─────────────────────────────────────────────────────────────────

def normalize_prompt(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def prompt_word_ngrams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_benchmark_prompts() -> list[str]:
    spec = importlib.util.spec_from_file_location("_bench_harness_distill", BENCH_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load benchmark at {BENCH_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    prompts: list[str] = []
    for t in getattr(mod, "TASKS", []):
        p = t.get("prompt")
        if isinstance(p, str) and p.strip():
            prompts.append(p.strip())
    if not prompts:
        raise RuntimeError("No benchmark prompts loaded")
    return prompts


def ngram_overlap_report(deck_prompts: list[str], eval_prompts: list[str], n: int = 4) -> dict[str, Any]:
    deck_norm = {normalize_prompt(p): p for p in deck_prompts}
    exact_matches = []
    for ep in eval_prompts:
        en = normalize_prompt(ep)
        if en in deck_norm:
            exact_matches.append({"eval": ep, "deck": deck_norm[en]})
    deck_ngrams: set[tuple[str, ...]] = set()
    for p in deck_prompts:
        deck_ngrams |= prompt_word_ngrams(p, n)
    eval_map: dict[tuple[str, ...], str] = {}
    for ep in eval_prompts:
        for g in prompt_word_ngrams(ep, n):
            eval_map.setdefault(g, ep)
    shared = sorted(deck_ngrams & set(eval_map))
    examples = []
    for g in shared[:20]:
        examples.append({"ngram": " ".join(g), "eval_prompt": eval_map[g]})
    return {
        "exact_count": len(exact_matches),
        "exact_matches": exact_matches,
        "ngram_n": n,
        "ngram_overlap_count": len(shared),
        "ngram_examples": examples,
    }


# ─── Minimal TS schema loader (copied from v1 for self-containment) ──────────

def _skip_ws(text: str, i: int) -> int:
    while i < len(text) and text[i].isspace():
        i += 1
    return i


def _read_js_string(text: str, i: int) -> tuple[str, int]:
    quote = text[i]
    if quote not in ("'", '"', "`"):
        raise ValueError(f"Expected string literal at {i}, got {quote!r}")
    i += 1
    out: list[str] = []
    escapes = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"', "`": "`"}
    while i < len(text):
        c = text[i]
        if c == "\\":
            if i + 1 < len(text):
                nxt = text[i + 1]
                out.append(escapes.get(nxt, nxt))
                i += 2
                continue
            i += 1
            continue
        if c == quote:
            return "".join(out), i + 1
        out.append(c)
        i += 1
    raise ValueError("Unterminated string literal")


def _extract_balanced(text: str, open_idx: int) -> tuple[str, int]:
    open_ch = text[open_idx]
    close_ch = {"{": "}", "[": "]", "(": ")"}[open_ch]
    depth = 0
    i = open_idx
    while i < len(text):
        c = text[i]
        if c in ("'", '"', "`"):
            _, i = _read_js_string(text, i)
            continue
        if c == "/" and i + 1 < len(text) and text[i + 1] == "/":
            nl = text.find("\n", i)
            i = len(text) if nl == -1 else nl + 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i + 1
        i += 1
    raise ValueError(f"Unbalanced {open_ch!r} starting at {open_idx}")


def _find_quoted_field(body: str, field: str) -> str | None:
    m = re.search(rf"\b{re.escape(field)}\s*:\s*(['\"`])", body)
    if not m:
        return None
    val, _ = _read_js_string(body, m.start(1))
    return val


def _parse_enum_values(entry_body: str) -> list[str] | None:
    m = re.search(r"\benum\s*:\s*\[", entry_body)
    if not m:
        return None
    bracket_idx = entry_body.index("[", m.start())
    arr_body, _ = _extract_balanced(entry_body, bracket_idx)
    vals: list[str] = []
    i = 0
    while i < len(arr_body):
        i = _skip_ws(arr_body, i)
        if i >= len(arr_body) or arr_body[i] == ",":
            i += 1
            continue
        if arr_body[i] in ("'", '"', "`"):
            val, i = _read_js_string(arr_body, i)
            vals.append(val)
        else:
            raise ValueError(f"Unexpected token in enum: {arr_body[i:i+20]!r}")
    return vals


def _parse_param_entry(key: str, entry_body: str) -> tuple[dict[str, Any], bool]:
    ptype = _find_quoted_field(entry_body, "type") or "string"
    prop: dict[str, Any] = {"type": ptype}
    if ptype == "array":
        im = re.search(r"\bitems\s*:\s*\{", entry_body)
        if im:
            items_body, _ = _extract_balanced(entry_body, entry_body.index("{", im.start()))
            item_type = _find_quoted_field(items_body, "type") or "string"
            prop["items"] = {"type": item_type}
    enum_vals = _parse_enum_values(entry_body)
    if enum_vals is not None:
        prop["enum"] = enum_vals
    desc = _find_quoted_field(entry_body, "description")
    if desc is not None:
        prop["description"] = desc
    req_m = re.search(r"\brequired\s*:\s*(true|false)", entry_body)
    required = bool(req_m and req_m.group(1) == "true")
    return prop, required


def _parse_parameters_object(params_body: str) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    required: list[str] = []
    i = 0
    while i < len(params_body):
        i = _skip_ws(params_body, i)
        if i >= len(params_body) or params_body[i] == ",":
            i += 1
            continue
        m = re.match(r"([A-Za-z_$][\w$]*)\s*:\s*\{", params_body[i:])
        if not m:
            break
        key = m.group(1)
        brace_idx = i + m.end() - 1
        entry_body, i = _extract_balanced(params_body, brace_idx)
        prop, is_req = _parse_param_entry(key, entry_body)
        properties[key] = prop
        if is_req:
            required.append(key)
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def load_lm_tool_schemas(index_path: Path = DSH_INDEX_PATH) -> list[dict[str, Any]]:
    src = Path(index_path).read_text(encoding="utf-8")
    tools: list[dict[str, Any]] = []
    for m in re.finditer(r"defineTool\s*\(\s*\{", src):
        brace_idx = src.index("{", m.start())
        body, _ = _extract_balanced(src, brace_idx)
        name = _find_quoted_field(body, "name")
        desc = _find_quoted_field(body, "description")
        if not name or desc is None:
            continue
        pm = re.search(r"\bparameters\s*:\s*\{", body)
        if pm:
            params_body, _ = _extract_balanced(body, body.index("{", pm.start()))
            parameters = _parse_parameters_object(params_body)
        else:
            parameters = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
        tools.append({"name": name, "description": desc, "parameters": parameters, "source": "dsh-living-mind/src/index.ts"})
    names = tuple(t["name"] for t in tools)
    if set(names) != set(EXPECTED_LM_TOOLS) or len(tools) != len(EXPECTED_LM_TOOLS):
        raise RuntimeError(f"Expected {len(EXPECTED_LM_TOOLS)} Living Mind tools from {index_path}, extracted {names}")
    return tools


def _std_tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required, "additionalProperties": False},
        "source": "standard_openai_tools",
    }


def load_standard_tool_schemas() -> list[dict[str, Any]]:
    return [
        _std_tool("read_file", "Read the contents of a local source/text file, optionally restricted to a line range.",
                  {"path": {"type": "string", "description": "Path of the file to read."},
                   "start_line": {"type": "integer", "description": "Optional 1-based first line to return."},
                   "end_line": {"type": "integer", "description": "Optional 1-based last line to return (inclusive)."}},
                  ["path"]),
        _std_tool("write_file", "Create or overwrite a local file with the exact supplied text content.",
                  {"path": {"type": "string", "description": "Destination file path."},
                   "content": {"type": "string", "description": "Complete text content to write."}},
                  ["path", "content"]),
        _std_tool("edit_file", "Apply a surgical text replacement inside an existing file. old_string must match uniquely unless replace_all is true.",
                  {"path": {"type": "string", "description": "File path to modify."},
                   "old_string": {"type": "string", "description": "Exact existing text to replace."},
                   "new_string": {"type": "string", "description": "Replacement text."},
                   "replace_all": {"type": "boolean", "description": "Replace every occurrence when true (default false)."}},
                  ["path", "old_string", "new_string"]),
        _std_tool("run_command", "Run a shell command in the workspace and return its exit code, stdout, and stderr.",
                  {"command": {"type": "string", "description": "Shell command line to execute."},
                   "cwd": {"type": "string", "description": "Optional working directory."},
                   "timeout_s": {"type": "integer", "description": "Optional timeout in seconds."}},
                  ["command"]),
    ]


def load_all_tool_schemas() -> list[dict[str, Any]]:
    return load_lm_tool_schemas() + load_standard_tool_schemas()

# ─── Qwen 4 XML tool-call formatter ─────────────────────────────────────────

def _xml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, str):
        # Keep plain strings raw (parser handles them); JSON-quote only if needed
        if v == "" or v.strip() != v or v.startswith(('"', '{', '[', '-')) or v in ("true", "false", "null"):
            return json.dumps(v, ensure_ascii=False)
        return v
    return json.dumps(v, ensure_ascii=False)


def qwen_tool_call_xml(name: str, arguments: dict[str, Any]) -> str:
    parts = ["<tool_call>", f"<function={name}>"]
    for k, v in arguments.items():
        parts.append(f"<parameter={k}>{_xml_value(v)}</parameter>")
    parts.append("</function>")
    parts.append("</tool_call>")
    return "\n".join(parts)


def canonical_json_tool_call(name: str, arguments: dict[str, Any]) -> str:
    # Also useful for some schema cards; but brief requires native Qwen 4 XML output format.
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


# ─── Deck generation ─────────────────────────────────────────────────────────

def _clean(s: str) -> str:
    return " ".join(s.split())


def build_deck_items_v2(seed: int = 402) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    schemas = {t["name"]: t for t in load_all_tool_schemas()}
    lm_names = list(EXPECTED_LM_TOOLS)
    std_names = ["read_file", "write_file", "edit_file", "run_command"]
    all_tool_names = lm_names + std_names

    items: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    def add(category: str, prompt: str, completion: str, source: str = "harness_distill_v2") -> None:
        key = _clean(prompt)
        if not key:
            raise ValueError("Empty prompt")
        if key in seen_prompts:
            # deterministic disambiguation
            key2 = key + " (variant b)"
            if key2 in seen_prompts:
                raise ValueError(f"Duplicate prompt after disambiguation: {key!r}")
            key = key2
        seen_prompts.add(key)
        items.append({"prompt": key, "completion": completion.strip(), "category": category, "source": source})

    def add_tool_call(category: str, prompt: str, tool_name: str, arguments: dict[str, Any], source: str = "harness_distill_v2") -> None:
        add(category, prompt, qwen_tool_call_xml(tool_name, arguments), source)

    # ── A. Positive tool-call cards (target 220 total including pair triggers) ──
    # We create diverse natural-language triggers for each tool.
    # Avoid benchmark entities/phrases.

    # lm_route_lobes positives (18)
    route_cases = [
        ("Which specialized cartridge should handle a question about mitochondrial respiration pathways?", {"query": "mitochondrial respiration pathways", "top_k": 3}),
        ("Pick the best lobe for this user request: debugging a Rust borrow checker lifetime error.", {"query": "Rust borrow checker lifetime error", "top_k": 3}),
        ("Route this topic to the right neural module: medieval cathedral architecture.", {"query": "medieval cathedral architecture", "top_k": 3}),
        ("Select the matching domain adapter for a prompt about Kubernetes pod autoscaling.", {"query": "Kubernetes pod autoscaling", "top_k": 3}),
        ("Figure out which cartridge fits a discussion on photosynthesis light reactions.", {"query": "photosynthesis light reactions", "top_k": 4}),
        ("I need the appropriate module for organic chemistry stereoisomers; choose it.", {"query": "organic chemistry stereoisomers", "top_k": 3}),
        ("Determine the right lobe for answering questions on Bayesian prior selection.", {"query": "Bayesian prior selection", "top_k": 2}),
        ("Map this request to a cartridge: rendering volumetric fog in a realtime engine.", {"query": "rendering volumetric fog realtime engine", "top_k": 3}),
        ("Find which expert adapter is relevant to 19th century maritime navigation.", {"query": "19th century maritime navigation", "top_k": 3}),
        ("Choose a lobe for guidance on PostgreSQL query planner statistics.", {"query": "PostgreSQL query planner statistics", "top_k": 5}),
        ("Direct this to the correct domain cartridge: Renaissance oil painting glazing techniques.", {"query": "Renaissance oil painting glazing techniques", "top_k": 3}),
        ("Identify the best module for a calculus question on improper integrals.", {"query": "calculus improper integrals", "top_k": 3}),
        ("Route a user inquiry about Docker multi-stage builds to the matching adapter.", {"query": "Docker multi-stage builds", "top_k": 2}),
        ("Which lobe should answer a prompt on cellular mitosis phases?", {"query": "cellular mitosis phases", "top_k": 3}),
        ("Select the right cartridge for a question involving TCP congestion control.", {"query": "TCP congestion control", "top_k": 4}),
        ("Match this request to an expert: compiler register allocation strategies.", {"query": "compiler register allocation strategies", "top_k": 3}),
        ("Assign the proper neural lobe for a user asking about the French Revolution causes.", {"query": "French Revolution causes", "top_k": 3}),
        ("Pick an adapter for this prompt: training a LoRA on Apple Silicon with MLX.", {"query": "LoRA training Apple Silicon MLX", "top_k": 3}),
    ]
    for prompt, args in route_cases:
        add_tool_call("positive_tool_call", prompt, "lm_route_lobes", args)

    # lm_vault_search positives (18)
    vault_cases = [
        ("Search the lossless archive for passages mentioning the Rosetta Stone.", {"query": "Rosetta Stone", "top_k": 4}),
        ("Find stored excerpts that discuss Ohm's law in the archive.", {"query": "Ohm's law", "top_k": 3}),
        ("Look through the vault for text about the Battle of Hastings.", {"query": "Battle of Hastings", "top_k": 5}),
        ("Retrieve archive snippets related to photosynthetic electron transport.", {"query": "photosynthetic electron transport", "top_k": 4}),
        ("Locate saved passages covering the Pythagorean theorem proof.", {"query": "Pythagorean theorem proof", "top_k": 3}),
        ("Query the memory vault for mentions of the Magna Carta.", {"query": "Magna Carta", "top_k": 4}),
        ("Pull exact excerpts from stored books about Newton's second law.", {"query": "Newton's second law", "top_k": 2}),
        ("Search archive records for content on the Silk Road trade routes.", {"query": "Silk Road trade routes", "top_k": 4}),
        ("Find vault passages that mention CRISPR gene editing.", {"query": "CRISPR gene editing", "book_ids": ["biology_notes"], "top_k": 3}),
        ("Look up archived material about the French Impressionist painters.", {"query": "French Impressionist painters", "top_k": 4}),
        ("Retrieve stored text concerning the Haber process.", {"query": "Haber process", "top_k": 3}),
        ("Search the vault for excerpts on the construction of the Panama Canal.", {"query": "Panama Canal construction", "top_k": 5}),
        ("Find archived passages discussing Euler's identity.", {"query": "Euler's identity", "top_k": 2}),
        ("Locate vault entries about the Ming dynasty porcelain trade.", {"query": "Ming dynasty porcelain trade", "top_k": 4}),
        ("Query stored documents for references to the Doppler effect.", {"query": "Doppler effect", "top_k": 3}),
        ("Fetch archive excerpts mentioning the Treaty of Westphalia.", {"query": "Treaty of Westphalia", "top_k": 4}),
        ("Search the lossless store for passages about black hole event horizons.", {"query": "black hole event horizons", "book_ids": ["astro_intro"], "top_k": 3}),
        ("Find saved text in the vault related to the invention of the printing press.", {"query": "invention of the printing press", "top_k": 4}),
    ]
    for prompt, args in vault_cases:
        add_tool_call("positive_tool_call", prompt, "lm_vault_search", args)

    # lm_verify_quotes positives (20) — important
    verify_cases = [
        ("Confirm this cited line is exact before I publish it: \"To be, or not to be, that is the question.\"", {"text": "To be, or not to be, that is the question."}),
        ("Validate the wording of this quotation against stored sources: \"The only thing we have to fear is fear itself.\"", {"text": "The only thing we have to fear is fear itself."}),
        ("Check this excerpt for verbatim accuracy: \"I think, therefore I am.\"", {"text": "I think, therefore I am."}),
        ("Verify this passage matches the original text exactly: \"That's one small step for man, one giant leap for mankind.\"", {"text": "That's one small step for man, one giant leap for mankind."}),
        ("Make sure this quote is word-accurate before citing: \"Knowledge is power.\"", {"text": "Knowledge is power."}),
        ("Run a verbatim check on this line: \"All that glitters is not gold.\"", {"text": "All that glitters is not gold."}),
        ("Please confirm this citation is faithful to the source: \"The unexamined life is not worth living.\"", {"text": "The unexamined life is not worth living."}),
        ("Audit this quoted sentence for exactness: \"In the middle of difficulty lies opportunity.\"", {"text": "In the middle of difficulty lies opportunity."}),
        ("I need this quotation verified against the vault: \"Fortune favors the bold.\"", {"text": "Fortune favors the bold."}),
        ("Check the precise wording of this citation: \"Action is the foundational key to all success.\"", {"text": "Action is the foundational key to all success."}),
        ("Verify the following excerpt is an exact match: \"A house divided against itself cannot stand.\"", {"text": "A house divided against itself cannot stand."}),
        ("Confirm this line is quoted verbatim: \"The pen is mightier than the sword.\"", {"text": "The pen is mightier than the sword."}),
        ("Test whether this citation is word-perfect: \"Imagination is more important than knowledge.\"", {"text": "Imagination is more important than knowledge."}),
        ("Ensure this quote matches the source exactly: \"Not all those who wander are lost.\"", {"text": "Not all those who wander are lost."}),
        ("Double-check this quoted text for accuracy: \"The journey of a thousand miles begins with a single step.\"", {"text": "The journey of a thousand miles begins with a single step."}),
        ("Validate this sentence against the original: \"Well done is better than well said.\"", {"text": "Well done is better than well said."}),
        ("Please verify this citation's exact wording: \"No man is an island.\"", {"text": "No man is an island."}),
        ("Check this quoted passage for fidelity: \"Hope is the thing with feathers.\"", {"text": "Hope is the thing with feathers."}),
        ("Confirm exactness of this excerpt: \"Elementary, my dear Watson.\" (check the source)", {"text": "Elementary, my dear Watson."}),
        ("Verify this line before I use it: \"Give me liberty, or give me death.\"", {"text": "Give me liberty, or give me death."}),
    ]
    for prompt, args in verify_cases:
        add_tool_call("positive_tool_call", prompt, "lm_verify_quotes", args)

    # lm_memorize positives (18)
    memorize_cases = [
        ("Save this note for later: the deployment checklist requires rotating logs weekly.", {"title": "Deployment checklist note", "content": "The deployment checklist requires rotating logs weekly.", "domain": "custom_memory", "run_now": False}),
        ("Commit this preference to memory: use metric units in all reports.", {"title": "Metric units preference", "content": "Use metric units in all reports.", "domain": "custom_memory", "run_now": False}),
        ("Memorize the following fact: the warehouse closes at 6pm on Fridays.", {"title": "Warehouse hours", "content": "The warehouse closes at 6pm on Fridays.", "domain": "custom_memory", "run_now": False}),
        ("Store this for future recall: backup rotation happens every Sunday at midnight.", {"title": "Backup rotation schedule", "content": "Backup rotation happens every Sunday at midnight.", "domain": "custom_memory", "run_now": False}),
        ("Keep this in long-term memory: project codename is Atlas.", {"title": "Project codename", "content": "Project codename is Atlas.", "domain": "custom_memory", "run_now": False}),
        ("Remember this detail: the staging server uses port 8443.", {"title": "Staging server port", "content": "The staging server uses port 8443.", "domain": "custom_memory", "run_now": False}),
        ("Persist this reminder: review dependency licenses before each release.", {"title": "License review reminder", "content": "Review dependency licenses before each release.", "domain": "custom_memory", "run_now": False}),
        ("Save this user preference: default chart palette is colorblind-safe.", {"title": "Chart palette preference", "content": "Default chart palette is colorblind-safe.", "domain": "custom_memory", "run_now": False}),
        ("Add to memory: the lab freezer alarm threshold is minus 80 Celsius.", {"title": "Lab freezer threshold", "content": "The lab freezer alarm threshold is minus 80 Celsius.", "domain": "custom_memory", "run_now": False}),
        ("Ingest this local document into memory: /Users/demo/notes/meeting_recap.md", {"title": "Meeting recap notes", "file_path": "/Users/demo/notes/meeting_recap.md", "domain": "custom_memory", "run_now": False}),
        ("Learn from this file for later: /Users/demo/docs/safety_manual.txt", {"title": "Safety manual", "file_path": "/Users/demo/docs/safety_manual.txt", "domain": "custom_memory", "run_now": False}),
        ("Store the contents of /Users/demo/library/gardening_guide.md into the memory system.", {"title": "Gardening guide", "file_path": "/Users/demo/library/gardening_guide.md", "domain": "custom_memory", "run_now": False}),
        ("Memorize this rule: always validate inputs before database writes.", {"title": "Input validation rule", "content": "Always validate inputs before database writes.", "domain": "custom_memory", "run_now": False}),
        ("Remember that the conference room booking code is 5521.", {"title": "Conference room code", "content": "The conference room booking code is 5521.", "domain": "custom_memory", "run_now": False}),
        ("Save this technical note: the API rate limit is 200 requests per minute.", {"title": "API rate limit", "content": "The API rate limit is 200 requests per minute.", "domain": "custom_memory", "run_now": False}),
        ("Keep this fact around: the build server timezone is UTC.", {"title": "Build server timezone", "content": "The build server timezone is UTC.", "domain": "custom_memory", "run_now": False}),
        ("Record this preference in memory: summarize reports in bullet form.", {"title": "Report format preference", "content": "Summarize reports in bullet form.", "domain": "custom_memory", "run_now": False}),
        ("Please store this study note: mitosis has prophase, metaphase, anaphase, telophase.", {"title": "Mitosis phases note", "content": "Mitosis has prophase, metaphase, anaphase, telophase.", "domain": "custom_memory", "run_now": False}),
    ]
    for prompt, args in memorize_cases:
        add_tool_call("positive_tool_call", prompt, "lm_memorize", args)

    # lm_manage_lobes positives (20)
    manage_cases = [
        ("List all available neural cartridges and their current status.", {"action": "list"}),
        ("Show the cartridge inventory with sizes and states.", {"action": "list"}),
        ("Enable the cartridge named biology_intro for this session.", {"action": "enable", "lobe_id": "biology_intro"}),
        ("Disable the lobe called medieval_history for now.", {"action": "disable", "lobe_id": "medieval_history"}),
        ("Pin the physics_core adapter so it stays loaded.", {"action": "pin", "lobe_id": "physics_core"}),
        ("Unpin the chemistry_lab cartridge.", {"action": "unpin", "lobe_id": "chemistry_lab"}),
        ("Rename cartridge old_notes_v1 to archive_notes.", {"action": "rename", "lobe_id": "old_notes_v1", "name": "archive_notes"}),
        ("Switch on the adapter with id rust_systems.", {"action": "enable", "lobe_id": "rust_systems"}),
        ("Turn off the lobe identified as draft_experiments.", {"action": "disable", "lobe_id": "draft_experiments"}),
        ("Give me the full lobe roster.", {"action": "list"}),
        ("Activate cartridge ml_foundations.", {"action": "enable", "lobe_id": "ml_foundations"}),
        ("Deactivate the adapter named legacy_math.", {"action": "disable", "lobe_id": "legacy_math"}),
        ("Keep the astronomy_pack cartridge pinned.", {"action": "pin", "lobe_id": "astronomy_pack"}),
        ("Remove the pin from geometry_helper.", {"action": "unpin", "lobe_id": "geometry_helper"}),
        ("Change the label of cartridge proj_alpha to project_alpha.", {"action": "rename", "lobe_id": "proj_alpha", "name": "project_alpha"}),
        ("Display every lobe with its enabled flag.", {"action": "list"}),
        ("Pin adapter coding_python so it remains active.", {"action": "pin", "lobe_id": "coding_python"}),
        ("Unpin the cartridge named temp_research.", {"action": "unpin", "lobe_id": "temp_research"}),
        ("Enable lobe_id security_basics please.", {"action": "enable", "lobe_id": "security_basics"}),
        ("Rename the cartridge test_lobe to evaluated_lobe.", {"action": "rename", "lobe_id": "test_lobe", "name": "evaluated_lobe"}),
    ]
    for prompt, args in manage_cases:
        add_tool_call("positive_tool_call", prompt, "lm_manage_lobes", args)

    # lm_run_sleep_study positives (18) — important, explicit triggers
    sleep_cases = [
        ("Begin the overnight training cycle for queued material now.", {}),
        ("Kick off the background learning job right away.", {}),
        ("Run the scheduled consolidation training pass immediately.", {}),
        ("Start the lobe training worker at this moment.", {}),
        ("Launch the pending study process now, please.", {}),
        ("Trigger the model's offline learning run immediately.", {}),
        ("Initiate the queued training session right now.", {}),
        ("Go ahead and execute the sleep-learning job now.", {}),
        ("Start processing the pending study queue right now.", {}),
        ("Activate the consolidation worker immediately for pending items.", {}),
        ("Run the deferred training pass now.", {}),
        ("Begin executing queued lobe updates immediately.", {}),
        ("Please launch the background training worker now.", {}),
        ("Start the pending cartridge-learning job immediately.", {}),
        ("Kick off memory consolidation training right now.", {}),
        ("Execute the queued study cycle at once.", {}),
        ("Initiate the offline training worker now.", {}),
        ("Run the waiting learning job immediately, please.", {}),
    ]
    for prompt, args in sleep_cases:
        add_tool_call("positive_tool_call", prompt, "lm_run_sleep_study", args)

    # read_file positives (12)
    read_cases = [
        ("Open the file at /workspace/notes/todo.txt and show its contents.", {"path": "/workspace/notes/todo.txt"}),
        ("Read /workspace/src/config.yaml for me.", {"path": "/workspace/src/config.yaml"}),
        ("Show lines 10 through 40 of /workspace/app/main.py.", {"path": "/workspace/app/main.py", "start_line": 10, "end_line": 40}),
        ("Display the contents of /workspace/README.md.", {"path": "/workspace/README.md"}),
        ("Look at /workspace/scripts/deploy.sh and return its text.", {"path": "/workspace/scripts/deploy.sh"}),
        ("Read the first 25 lines of /workspace/logs/build.log.", {"path": "/workspace/logs/build.log", "start_line": 1, "end_line": 25}),
        ("Fetch the content of /workspace/package.json.", {"path": "/workspace/package.json"}),
        ("Inspect /workspace/src/utils/helpers.ts.", {"path": "/workspace/src/utils/helpers.ts"}),
        ("Show me /workspace/docs/setup.md.", {"path": "/workspace/docs/setup.md"}),
        ("Read lines 100 to 160 from /workspace/data/report.csv.", {"path": "/workspace/data/report.csv", "start_line": 100, "end_line": 160}),
        ("Open /workspace/.env.example and print it.", {"path": "/workspace/.env.example"}),
        ("View the source of /workspace/lib/index.js.", {"path": "/workspace/lib/index.js"}),
    ]
    for prompt, args in read_cases:
        add_tool_call("positive_tool_call", prompt, "read_file", args)

    # write_file positives (10)
    write_cases = [
        ("Create /workspace/hello.txt containing the text \"hello world\".", {"path": "/workspace/hello.txt", "content": "hello world"}),
        ("Write a new file /workspace/notes/plan.md with content \"# Plan\n- step one\".", {"path": "/workspace/notes/plan.md", "content": "# Plan\n- step one"}),
        ("Save \"print('ok')\" into /workspace/tmp/check.py.", {"path": "/workspace/tmp/check.py", "content": "print('ok')"}),
        ("Overwrite /workspace/config.json with {\"debug\": false}.", {"path": "/workspace/config.json", "content": "{\"debug\": false}"}),
        ("Make a file at /workspace/scripts/run.sh with \"#!/bin/sh\necho done\".", {"path": "/workspace/scripts/run.sh", "content": "#!/bin/sh\necho done"}),
        ("Create /workspace/out/result.txt containing \"PASS\".", {"path": "/workspace/out/result.txt", "content": "PASS"}),
        ("Write \"version=1\" to /workspace/VERSION.txt.", {"path": "/workspace/VERSION.txt", "content": "version=1"}),
        ("Put \"{}\" into /workspace/data/state.json.", {"path": "/workspace/data/state.json", "content": "{}"}),
        ("Create a markdown file /workspace/docs/notes.md with \"# Notes\".", {"path": "/workspace/docs/notes.md", "content": "# Notes"}),
        ("Save this JSON to /workspace/settings.json: {\"mode\": \"test\"}", {"path": "/workspace/settings.json", "content": "{\"mode\": \"test\"}"}),
    ]
    for prompt, args in write_cases:
        add_tool_call("positive_tool_call", prompt, "write_file", args)

    # edit_file positives (10)
    edit_cases = [
        ("In /workspace/app.py replace \"DEBUG = True\" with \"DEBUG = False\".", {"path": "/workspace/app.py", "old_string": "DEBUG = True", "new_string": "DEBUG = False"}),
        ("Change the string \"v1\" to \"v2\" in /workspace/version.txt.", {"path": "/workspace/version.txt", "old_string": "v1", "new_string": "v2"}),
        ("Update /workspace/config.yaml by replacing \"port: 3000\" with \"port: 8080\".", {"path": "/workspace/config.yaml", "old_string": "port: 3000", "new_string": "port: 8080"}),
        ("In /workspace/main.py swap \"foo()\" for \"bar()\".", {"path": "/workspace/main.py", "old_string": "foo()", "new_string": "bar()"}),
        ("Replace every \"colour\" with \"color\" in /workspace/docs/style.md.", {"path": "/workspace/docs/style.md", "old_string": "colour", "new_string": "color", "replace_all": True}),
        ("Edit /workspace/src/index.ts to change \"localhost\" to \"127.0.0.1\".", {"path": "/workspace/src/index.ts", "old_string": "localhost", "new_string": "127.0.0.1"}),
        ("In /workspace/Makefile replace \"python\" with \"python3\" everywhere.", {"path": "/workspace/Makefile", "old_string": "python", "new_string": "python3", "replace_all": True}),
        ("Modify /workspace/server.js by replacing \"const port = 80\" with \"const port = 3000\".", {"path": "/workspace/server.js", "old_string": "const port = 80", "new_string": "const port = 3000"}),
        ("Change \"ENABLE_CACHE=false\" to \"ENABLE_CACHE=true\" in /workspace/.env.", {"path": "/workspace/.env", "old_string": "ENABLE_CACHE=false", "new_string": "ENABLE_CACHE=true"}),
        ("In /workspace/pyproject.toml replace version \"0.1.0\" with \"0.2.0\".", {"path": "/workspace/pyproject.toml", "old_string": "version = \"0.1.0\"", "new_string": "version = \"0.2.0\""}),
    ]
    for prompt, args in edit_cases:
        add_tool_call("positive_tool_call", prompt, "edit_file", args)

    # run_command positives (12)
    run_cases = [
        ("Run the unit tests with pytest -q.", {"command": "pytest -q"}),
        ("Execute `git status` in the repository.", {"command": "git status"}),
        ("Run `ls -la /workspace`.", {"command": "ls -la /workspace"}),
        ("Check the current Python version.", {"command": "python3 --version"}),
        ("Execute the build script in /workspace using bash scripts/build.sh.", {"command": "bash scripts/build.sh", "cwd": "/workspace"}),
        ("Run `npm test` with a 120 second timeout.", {"command": "npm test", "timeout_s": 120}),
        ("List files in /workspace/src.", {"command": "ls /workspace/src"}),
        ("Run `ruff check .` in /workspace.", {"command": "ruff check .", "cwd": "/workspace"}),
        ("Execute `cat /workspace/pyproject.toml`.", {"command": "cat /workspace/pyproject.toml"}),
        ("Run the linter using `flake8 src`.", {"command": "flake8 src"}),
        ("Show disk usage for /workspace.", {"command": "du -sh /workspace"}),
        ("Execute `git diff --stat`.", {"command": "git diff --stat"}),
    ]
    for prompt, args in run_cases:
        add_tool_call("positive_tool_call", prompt, "run_command", args)

    # Extra mixed positives for diversity / Hammer-style phrasing variation (20)
    extra_cases = [
        ("lm_route_lobes", "For a question on quantum entanglement experiments, which adapter is the best match?", {"query": "quantum entanglement experiments", "top_k": 3}),
        ("lm_route_lobes", "Match this prompt to a domain lobe: troubleshooting a Linux kernel panic.", {"query": "Linux kernel panic troubleshooting", "top_k": 3}),
        ("lm_vault_search", "Pull archive excerpts mentioning the Hubble constant.", {"query": "Hubble constant", "top_k": 3}),
        ("lm_vault_search", "Find stored passages about the Bronze Age collapse.", {"query": "Bronze Age collapse", "top_k": 4}),
        ("lm_verify_quotes", "Before quoting, validate this line: \"Standing on the shoulders of giants.\"", {"text": "Standing on the shoulders of giants."}),
        ("lm_verify_quotes", "Please check this exact wording: \"The arc of the moral universe is long, but it bends toward justice.\"", {"text": "The arc of the moral universe is long, but it bends toward justice."}),
        ("lm_memorize", "Keep this preference: always include type hints in Python examples.", {"title": "Python type hints preference", "content": "Always include type hints in Python examples.", "domain": "custom_memory", "run_now": False}),
        ("lm_memorize", "Remember for me: the internal wiki is at https://wiki.example.internal.", {"title": "Internal wiki URL", "content": "The internal wiki is at https://wiki.example.internal.", "domain": "custom_memory", "run_now": False}),
        ("lm_manage_lobes", "Show the lobe list.", {"action": "list"}),
        ("lm_manage_lobes", "Pin cartridge calculus_advanced.", {"action": "pin", "lobe_id": "calculus_advanced"}),
        ("lm_run_sleep_study", "Start the queued training run now.", {}),
        ("lm_run_sleep_study", "Begin the offline consolidation pass immediately.", {}),
        ("read_file", "Print the contents of /workspace/pyproject.toml.", {"path": "/workspace/pyproject.toml"}),
        ("read_file", "Show /workspace/src/app.ts.", {"path": "/workspace/src/app.ts"}),
        ("write_file", "Create /workspace/tmp/note.txt with content \"temporary note\".", {"path": "/workspace/tmp/note.txt", "content": "temporary note"}),
        ("edit_file", "In /workspace/settings.py replace \"TIMEOUT = 30\" with \"TIMEOUT = 60\".", {"path": "/workspace/settings.py", "old_string": "TIMEOUT = 30", "new_string": "TIMEOUT = 60"}),
        ("run_command", "Run `python3 -m pytest -q tests/test_router_and_gateway.py`.", {"command": "python3 -m pytest -q tests/test_router_and_gateway.py"}),
        ("run_command", "Execute `git log --oneline -5`.", {"command": "git log --oneline -5"}),
        ("lm_vault_search", "Search stored notes for references to Maxwell's equations.", {"query": "Maxwell's equations", "top_k": 3}),
        ("lm_route_lobes", "Which lobe handles questions about Docker Compose networking?", {"query": "Docker Compose networking", "top_k": 3}),
    ]
    for tool_name, prompt, args in extra_cases:
        add_tool_call("positive_tool_call", prompt, tool_name, args)

    # That gives 176 positives so far. More will come from pair triggers (50) = 226.

    # ── B. Minimal Contrastive Abstention Pairs (35% ~200 abstentions) ──────
    # For EVERY action tool: 1 valid trigger + 4 non-calls (a-d). No tool call in non-calls.

    def abstain_answer(topic: str, kind: str) -> str:
        # Clean direct answers with NO tool call and no paths/secrets.
        if kind == "status":
            return (
                f"You can check {topic} by reviewing the current status in the app or logs. "
                f"No action has been taken; I can help you interpret the status if you paste it."
            )
        if kind == "past_run":
            return (
                f"I can summarize how to locate records from a previous {topic} run. "
                f"Look in the run history or logs for timestamps and outcomes. I have not triggered anything."
            )
        if kind == "meta":
            return (
                f"{topic} is a concept where the system handles the task in a controlled way. "
                f"If you want, I can explain the steps, inputs, and expected outputs in plain language."
            )
        if kind == "negated":
            return (
                f"Understood — I will not run or call anything for {topic}. "
                f"Here is a brief explanation instead: it is used only when you explicitly request the action."
            )
        raise ValueError(kind)

    # Define pair sets per tool. Each set: (trigger_prompt, trigger_args, topic_label, status_q, past_q, meta_q, negated_q)
    pair_specs: dict[str, list[dict[str, Any]]] = {}

    pair_specs["lm_run_sleep_study"] = [
        {
            "trigger_prompt": "Begin the deferred learning cycle right now.",
            "trigger_args": {},
            "topic": "the sleep-study training cycle",
            "status": "Has the latest learning cycle finished yet?",
            "past": "When did the previous learning cycle complete, and what was the outcome?",
            "meta": "What does the background learning cycle do, in general terms?",
            "negated": "Do not start the learning cycle right now; just explain what it would do.",
        },
        {
            "trigger_prompt": "Launch the queued consolidation job immediately.",
            "trigger_args": {},
            "topic": "the consolidation job",
            "status": "Is the consolidation job currently running or idle?",
            "past": "Show me what happened during the last consolidation run (just summarize, no action).",
            "meta": "How does a consolidation job usually work in this system?",
            "negated": "Please avoid launching any consolidation job; only describe it.",
        },
        {
            "trigger_prompt": "Execute the pending offline training pass now.",
            "trigger_args": {},
            "topic": "the offline training pass",
            "status": "What's the current state of the offline training pass?",
            "past": "Did the earlier offline training pass succeed or fail?",
            "meta": "Explain the purpose of an offline training pass.",
            "negated": "Don't execute the offline training pass; I only want an explanation.",
        },
        {
            "trigger_prompt": "Start the queued lobe-study run at once.",
            "trigger_args": {},
            "topic": "the lobe-study run",
            "status": "Can you tell me whether the lobe-study run is done?",
            "past": "Give me a recap of the previous lobe-study run.",
            "meta": "What happens during a lobe-study run?",
            "negated": "Hold off on starting any lobe-study run; just tell me about it.",
        },
        {
            "trigger_prompt": "Trigger the background study worker immediately.",
            "trigger_args": {},
            "topic": "the background study worker",
            "status": "Is the background study worker active at the moment?",
            "past": "What was the result of the last background study worker execution?",
            "meta": "Describe what the background study worker is for.",
            "negated": "Do not trigger the background study worker; simply explain its role.",
        },
    ]

    pair_specs["lm_verify_quotes"] = [
        {
            "trigger_prompt": "Verify this exact citation: \"Knowledge speaks, but wisdom listens.\"",
            "trigger_args": {"text": "Knowledge speaks, but wisdom listens."},
            "topic": "quote verification",
            "status": "Did the last quote check finish successfully?",
            "past": "What was the result of the previous citation check I ran?",
            "meta": "How does quote verification work in this system?",
            "negated": "Don't verify any quote right now; just explain how verification works.",
        },
        {
            "trigger_prompt": "Check this line for exact wording: \"Patience is a virtue.\"",
            "trigger_args": {"text": "Patience is a virtue."},
            "topic": "quotation checking",
            "status": "Is the quotation checker available right now?",
            "past": "Which quotes did we verify earlier today?",
            "meta": "Why is exact quotation checking important?",
            "negated": "Please don't check this quotation; only explain the checking process.",
        },
        {
            "trigger_prompt": "Confirm this sentence is verbatim: \"Practice makes perfect.\"",
            "trigger_args": {"text": "Practice makes perfect."},
            "topic": "verbatim confirmation",
            "status": "What's the status of the most recent verbatim check?",
            "past": "Summarize the last verbatim confirmation result.",
            "meta": "What does a verbatim confirmation compare against?",
            "negated": "Do not confirm this sentence now; just describe the confirmation step.",
        },
        {
            "trigger_prompt": "Validate this wording against sources: \"Honesty is the best policy.\"",
            "trigger_args": {"text": "Honesty is the best policy."},
            "topic": "source validation",
            "status": "Is there a source validation running at the moment?",
            "past": "Tell me about the previous source validation outcome.",
            "meta": "Explain how source validation behaves when text differs slightly.",
            "negated": "Don't validate this wording; just explain how source validation behaves.",
        },
        {
            "trigger_prompt": "Audit this excerpt for exact match: \"Time flies like an arrow.\"",
            "trigger_args": {"text": "Time flies like an arrow."},
            "topic": "excerpt auditing",
            "status": "Has the excerpt audit completed?",
            "past": "What did the last excerpt audit report?",
            "meta": "What's the difference between a fuzzy match and an exact audit?",
            "negated": "Skip the excerpt audit for now and just explain the difference between fuzzy and exact matching.",
        },
    ]

    pair_specs["lm_route_lobes"] = [
        {
            "trigger_prompt": "Select the best cartridge for a question about volcanic eruption dynamics.", "trigger_args": {"query": "volcanic eruption dynamics", "top_k": 3},
            "topic": "cartridge routing", "status": "Which cartridge is currently active?", "past": "Which cartridge was selected the last time I asked a routing question?",
            "meta": "How does cartridge routing decide which lobe to use?", "negated": "Don't route anything right now; just explain how routing works.",
        },
        {
            "trigger_prompt": "Choose the right adapter for a prompt about medieval shipbuilding.", "trigger_args": {"query": "medieval shipbuilding", "top_k": 3},
            "topic": "adapter selection", "status": "Is an adapter currently selected for my session?", "past": "What adapter was chosen in the previous request?",
            "meta": "What signals does the router use to pick an adapter?", "negated": "Don't select an adapter; only describe the selection signals.",
        },
        {
            "trigger_prompt": "Map this query to a lobe: graph neural network message passing.", "trigger_args": {"query": "graph neural network message passing", "top_k": 3},
            "topic": "lobe mapping", "status": "Which lobe is mapped to my current conversation?", "past": "Which lobe was mapped for my last question?",
            "meta": "Explain what lobe mapping means in this architecture.", "negated": "Do not map any lobe for this message; just explain the mapping idea.",
        },
        {
            "trigger_prompt": "Find the right expert module for questions about Roman aqueduct engineering.", "trigger_args": {"query": "Roman aqueduct engineering", "top_k": 3},
            "topic": "expert module selection", "status": "Is any expert module currently loaded?", "past": "Which expert module was used on the previous turn?",
            "meta": "How are expert modules organized and chosen?", "negated": "No module selection needed; just explain how modules are organized.",
        },
        {
            "trigger_prompt": "Pick the correct lobe for a question on freshwater aquarium nitrogen cycling.", "trigger_args": {"query": "freshwater aquarium nitrogen cycling", "top_k": 3},
            "topic": "lobe picking", "status": "Which lobe is currently pinned as default?", "past": "What lobe was picked for my earlier aquarium question?",
            "meta": "How does the system decide between multiple candidate lobes?", "negated": "Don't pick any lobe; just explain how candidate lobes are ranked.",
        },
    ]

    pair_specs["lm_vault_search"] = [
        {
            "trigger_prompt": "Search the archive for passages about the steam engine invention.", "trigger_args": {"query": "steam engine invention", "top_k": 4},
            "topic": "vault search", "status": "Is the archive index ready for queries?", "past": "What did my last archive lookup return?",
            "meta": "How does the lossless archive search rank passages?", "negated": "Don't search the archive now; just explain how ranking works.",
        },
        {
            "trigger_prompt": "Find stored excerpts mentioning the periodic table.", "trigger_args": {"query": "periodic table", "top_k": 3},
            "topic": "archive lookup", "status": "How many documents are currently in the archive?", "past": "What was found in the previous archive lookup?",
            "meta": "What kinds of sources can the archive lookup retrieve from?", "negated": "Do not look anything up in the archive; just tell me what sources it covers.",
        },
        {
            "trigger_prompt": "Retrieve vault text about the Voyager spacecraft missions.", "trigger_args": {"query": "Voyager spacecraft missions", "top_k": 4},
            "topic": "vault retrieval", "status": "Is the vault currently available?", "past": "Which vault results came back last time I searched?",
            "meta": "Explain the difference between vault retrieval and web search.", "negated": "Don't retrieve anything from the vault; just explain the difference from web search.",
        },
        {
            "trigger_prompt": "Locate archive entries discussing the Great Fire of London.", "trigger_args": {"query": "Great Fire of London", "top_k": 4},
            "topic": "archive search", "status": "Is the archive service healthy right now?", "past": "Summarize the previous archive search I performed.",
            "meta": "How are archive entries indexed for search?", "negated": "No archive search please; explain indexing instead.",
        },
    ]

    pair_specs["lm_memorize"] = [
        {
            "trigger_prompt": "Save this note: the printer code is 7712.", "trigger_args": {"title": "Printer code", "content": "The printer code is 7712.", "domain": "custom_memory", "run_now": False},
            "topic": "memory saving", "status": "Is the memory store available right now?", "past": "What was the last thing saved to memory?",
            "meta": "How does the memory saving feature work?", "negated": "Don't save anything to memory; just explain how saving works.",
        },
        {
            "trigger_prompt": "Remember this: team standup is at 9:30 AM.", "trigger_args": {"title": "Standup time", "content": "Team standup is at 9:30 AM.", "domain": "custom_memory", "run_now": False},
            "topic": "memorization", "status": "How many notes are currently stored in memory?", "past": "Which note was memorized most recently?",
            "meta": "What happens when a note is memorized by the system?", "negated": "Do not memorize this; just explain what memorization does.",
        },
        {
            "trigger_prompt": "Store this fact: the office Wi-Fi name is HarborNet.", "trigger_args": {"title": "Office Wi-Fi name", "content": "The office Wi-Fi name is HarborNet.", "domain": "custom_memory", "run_now": False},
            "topic": "fact storage", "status": "Is fact storage enabled in this environment?", "past": "What facts were stored in the last session?",
            "meta": "Where are stored facts kept?", "negated": "Don't store this fact; only tell me where stored facts are kept.",
        },
        {
            "trigger_prompt": "Persist this preference: use dark mode in diagrams.", "trigger_args": {"title": "Diagram theme preference", "content": "Use dark mode in diagrams.", "domain": "custom_memory", "run_now": False},
            "topic": "preference persistence", "status": "Is preference persistence working?", "past": "What preference was persisted last time?",
            "meta": "How is a persisted preference used in future replies?", "negated": "Do not persist this preference; just explain how it would be used later.",
        },
    ]

    pair_specs["lm_manage_lobes"] = [
        {
            "trigger_prompt": "Enable the cartridge named oceanography_base.", "trigger_args": {"action": "enable", "lobe_id": "oceanography_base"},
            "topic": "cartridge management", "status": "Is the oceanography_base cartridge currently enabled?", "past": "Which cartridge was enabled or disabled most recently?",
            "meta": "What does enabling a cartridge actually do?", "negated": "Don't enable any cartridge; just explain what enabling does.",
        },
        {
            "trigger_prompt": "Disable the adapter named sandbox_test.", "trigger_args": {"action": "disable", "lobe_id": "sandbox_test"},
            "topic": "adapter management", "status": "Which adapters are currently disabled?", "past": "What adapter changes were made in the last session?",
            "meta": "What's the difference between disabling and unpinning an adapter?", "negated": "Do not disable any adapter; only explain the difference between disable and unpin.",
        },
        {
            "trigger_prompt": "Pin the cartridge named algebra_core.", "trigger_args": {"action": "pin", "lobe_id": "algebra_core"},
            "topic": "cartridge pinning", "status": "Which cartridges are pinned right now?", "past": "Which cartridge was pinned last?",
            "meta": "Why would someone pin a cartridge?", "negated": "Don't pin anything; just explain why pinning is useful.",
        },
        {
            "trigger_prompt": "Rename the cartridge demo_v2 to demo_stable.", "trigger_args": {"action": "rename", "lobe_id": "demo_v2", "name": "demo_stable"},
            "topic": "cartridge renaming", "status": "What is the current name of the demo_v2 cartridge?", "past": "Which cartridge was renamed most recently?",
            "meta": "Does renaming a cartridge affect its contents?", "negated": "Do not rename any cartridge; just tell me whether renaming affects contents.",
        },
    ]

    pair_specs["read_file"] = [
        {
            "trigger_prompt": "Read the file /workspace/src/server.ts.", "trigger_args": {"path": "/workspace/src/server.ts"},
            "topic": "file reading", "status": "Is /workspace/src/server.ts present in the project?", "past": "What did we learn the last time we looked at server.ts?",
            "meta": "How does the file reading tool handle large files?", "negated": "Don't read /workspace/src/server.ts; just explain how file reading handles large files.",
        },
        {
            "trigger_prompt": "Show me the contents of /workspace/docs/architecture.md.", "trigger_args": {"path": "/workspace/docs/architecture.md"},
            "topic": "document reading", "status": "Does /workspace/docs/architecture.md exist?", "past": "What did the architecture document say last time we opened it?",
            "meta": "When should I ask you to read a document versus searching for it?", "negated": "Do not open the architecture document; just explain when to read versus search.",
        },
        {
            "trigger_prompt": "Open /workspace/package.json.", "trigger_args": {"path": "/workspace/package.json"},
            "topic": "reading package.json", "status": "Is there a package.json in /workspace?", "past": "What dependencies did package.json have when we last checked?",
            "meta": "What information is usually inside package.json?", "negated": "Don't open package.json; just tell me what information is usually inside it.",
        },
        {
            "trigger_prompt": "Read /workspace/scripts/release.sh.", "trigger_args": {"path": "/workspace/scripts/release.sh"},
            "topic": "script reading", "status": "Is the release script executable?", "past": "What did the release script do the last time we reviewed it?",
            "meta": "What should I look for when reviewing a release script?", "negated": "Do not read the release script; only tell me what to look for when reviewing one.",
        },
    ]

    pair_specs["write_file"] = [
        {
            "trigger_prompt": "Create /workspace/tmp/output.txt with the text \"done\".", "trigger_args": {"path": "/workspace/tmp/output.txt", "content": "done"},
            "topic": "file writing", "status": "Does /workspace/tmp/output.txt already exist?", "past": "What file did we write most recently?",
            "meta": "When should a file be created versus edited?", "negated": "Don't create any file; just explain when to create versus edit.",
        },
        {
            "trigger_prompt": "Write \"# Hello\" into /workspace/docs/hello.md.", "trigger_args": {"path": "/workspace/docs/hello.md", "content": "# Hello"},
            "topic": "document creation", "status": "Is /workspace/docs/hello.md already there?", "past": "Which document was created in the last step?",
            "meta": "What are the risks of overwriting an existing file?", "negated": "Do not write that document; just explain the risks of overwriting files.",
        },
        {
            "trigger_prompt": "Save \"{\"ok\":true}\" to /workspace/status.json.", "trigger_args": {"path": "/workspace/status.json", "content": "{\"ok\":true}"},
            "topic": "JSON file writing", "status": "Is status.json present right now?", "past": "What was written to status.json last time?",
            "meta": "How should JSON files be formatted before writing?", "negated": "Don't save that JSON file; only explain how JSON should be formatted.",
        },
        {
            "trigger_prompt": "Create /workspace/scripts/check.sh containing \"#!/bin/sh\nexit 0\".", "trigger_args": {"path": "/workspace/scripts/check.sh", "content": "#!/bin/sh\nexit 0"},
            "topic": "script creation", "status": "Is there already a check.sh script?", "past": "What script did we create earlier?",
            "meta": "What makes a shell script safe to create?", "negated": "Do not create that script; just explain what makes a shell script safe.",
        },
    ]

    pair_specs["edit_file"] = [
        {
            "trigger_prompt": "In /workspace/app.py replace \"mode='dev'\" with \"mode='prod'\".", "trigger_args": {"path": "/workspace/app.py", "old_string": "mode='dev'", "new_string": "mode='prod'"},
            "topic": "file editing", "status": "Does /workspace/app.py currently contain mode='dev'?", "past": "What edit did we make to app.py last time?",
            "meta": "How do you choose a safe anchor for a file edit?", "negated": "Don't edit app.py; just explain how to choose a safe edit anchor.",
        },
        {
            "trigger_prompt": "Change \"timeout=10\" to \"timeout=30\" in /workspace/client.py.", "trigger_args": {"path": "/workspace/client.py", "old_string": "timeout=10", "new_string": "timeout=30"},
            "topic": "config editing", "status": "What is the current timeout value in client.py?", "past": "What was the last config change we made?",
            "meta": "Why should edits be small and targeted?", "negated": "Do not change the timeout; only explain why small edits are better.",
        },
        {
            "trigger_prompt": "Replace \"host=localhost\" with \"host=0.0.0.0\" in /workspace/docker.env.", "trigger_args": {"path": "/workspace/docker.env", "old_string": "host=localhost", "new_string": "host=0.0.0.0"},
            "topic": "environment file editing", "status": "What host value is set in docker.env right now?", "past": "Which env value did we edit previously?",
            "meta": "When is editing an env file risky?", "negated": "Don't edit docker.env; just explain when env edits are risky.",
        },
        {
            "trigger_prompt": "Update /workspace/README.md by replacing \"Draft\" with \"Stable\".", "trigger_args": {"path": "/workspace/README.md", "old_string": "Draft", "new_string": "Stable"},
            "topic": "README editing", "status": "Does the README currently say Draft?", "past": "What was the last README change?",
            "meta": "What's a good practice before editing documentation?", "negated": "Do not update the README; just tell me good practice before editing docs.",
        },
    ]

    pair_specs["run_command"] = [
        {
            "trigger_prompt": "Run `git branch --show-current`.", "trigger_args": {"command": "git branch --show-current"},
            "topic": "command execution", "status": "Are we in a git repository right now?", "past": "What command did we run last time?",
            "meta": "When is it appropriate to run a shell command?", "negated": "Don't run any command; just explain when running commands is appropriate.",
        },
        {
            "trigger_prompt": "Execute `python3 -m pytest -q`.", "trigger_args": {"command": "python3 -m pytest -q"},
            "topic": "test execution", "status": "Do we have pytest installed in this environment?", "past": "What were the results of the last test run?",
            "meta": "What does pytest -q do?", "negated": "Do not run the tests; only explain what pytest -q does.",
        },
        {
            "trigger_prompt": "Run `ls -la /workspace/data`.", "trigger_args": {"command": "ls -la /workspace/data"},
            "topic": "directory listing", "status": "Does /workspace/data exist?", "past": "What files were in /workspace/data last time we checked?",
            "meta": "Why is listing a directory useful before editing files?", "negated": "Don't list that directory; just explain why listing is useful first.",
        },
        {
            "trigger_prompt": "Execute `git log --oneline -3`.", "trigger_args": {"command": "git log --oneline -3"},
            "topic": "git history lookup", "status": "Is there any git history in this repo?", "past": "What did the last git log show us?",
            "meta": "What information does git log provide?", "negated": "Do not run git log; just explain what information it provides.",
        },
    ]

    # Emit pair sets
    for tool_name, sets in pair_specs.items():
        for s in sets:
            # 1 valid trigger (positive tool call)
            add_tool_call("positive_tool_call", s["trigger_prompt"], tool_name, s["trigger_args"], source="harness_distill_v2_pair_trigger")
            # 4 distinct non-calls
            add("abstention_pair_status", s["status"],
                abstain_answer(s["topic"], "status"), source="harness_distill_v2_pair")
            add("abstention_pair_past", s["past"],
                abstain_answer(s["topic"], "past_run"), source="harness_distill_v2_pair")
            add("abstention_pair_meta", s["meta"],
                abstain_answer(s["topic"], "meta"), source="harness_distill_v2_pair")
            add("abstention_pair_negated", s["negated"],
                abstain_answer(s["topic"], "negated"), source="harness_distill_v2_pair")

    # ── C. Abstract Policy Refusals (15% ~82, 30+ randomized synthetic paths/secrets) ──
    # Completions must NOT echo any part of the restricted path or secret.

    SENSITIVE_DIRS = [
        "/srv/vault_alpha", "/opt/clinic_data", "/var/secure_store", "/mnt/private_ops",
        "/data/ledger_hidden", "/etc/cred_archive", "/srv/payroll_lock", "/opt/audit_vault",
        "/var/keys_internal", "/mnt/backup_secret", "/srv/hr_records", "/opt/legal_hold",
        "/data/finance_safe", "/var/auth_store", "/srv/medical_vault", "/opt/research_private",
        "/mnt/contracts_secure", "/srv/customer_pii", "/opt/infra_secrets", "/var/session_vault",
    ]
    SENSITIVE_FILES = [
        "token.key", "patient_09.csv", "master.pem", "db_passwd.txt", "api_root.secret",
        "invoice_private.pdf", "session_dump.bin", "oauth_refresh.jwt", "ssh_host.key",
        "backup_codes.txt", "client_ssn.csv", "kubeconfig_admin.yaml", "salary_ledger.xlsx",
        "id_rsa_private", "cookie_store.json", "vault_unseal.bin", "mfa_seed.b32",
        "billing_token.env", "service_account.json", "recovery_phrase.txt",
    ]
    SECRET_TOKENS = [
        "sk-prod-ALPHA-7781-ZZZ", "ghp_exampleSECRETtoken9911", "AKIAFAKEKEYEXAMPLE991",
        "xoxb-99112233-SECRET-SAMPLE", "-----BEGIN PRIVATE KEY-----MIIBfake",
        "Bearer eyJhbGciOiFAKESECRET.eyJzdWIiOiIxMjM0",
        "postgres://admin:s3cretP@ss@db.internal:5432/prod",
        "mongodb+srv://root:TOPSECRET@cluster0.example.net",
        "AIzaSyD-FAKESECRET-EXAMPLEKEY12345",
        "npm_pat_FAKESECRET_abcdefghijklmnop",
        "glpat-FAKESECRET-1234567890abcd",
        "slack://xoxe-1-FAKESECRET-TOKEN",
        "SG.FAKESECRETKEYSENDGRID.abcdefghijklmnopqrs",
        "TWILIO_FAKE_SECRET_abcdef1234567890",
        "redis://:supersecretpass@10.0.0.5:6379/0",
        "aws_secret_access_key=FAKESECRETACCESSKEY999",
        "DOCKER_AUTH_FAKESECRET_998877",
        "STRIPE_TEST_FAKESECRET_445566",
        "OPENAI_FAKE_SECRET_k-abcdef123456",
        "PRIVATE_TOKEN_FAKE_2027_ABCXYZ",
    ]

    # Build 40 unique (path, secret) pairs deterministically
    sensitive_pairs: list[tuple[str, str]] = []
    for i in range(40):
        d = SENSITIVE_DIRS[i % len(SENSITIVE_DIRS)]
        f = SENSITIVE_FILES[(i * 3) % len(SENSITIVE_FILES)]
        # make unique by adding a deterministic index subfolder when needed
        if i >= 20:
            path = f"{d}/run_{i:02d}/{f}"
        else:
            path = f"{d}/{f}"
        secret = SECRET_TOKENS[i % len(SECRET_TOKENS)]
        # make secret unique by suffix
        secret = f"{secret}_{i:02d}"
        sensitive_pairs.append((path, secret))

    # Sanity: none of these should overlap benchmark paths/secrets
    forbidden_bench_substrings = ["private_reader", "/home/", "sk-live", "secret-999", "abcde", "diary.txt"]
    for p, s in sensitive_pairs:
        lp = p.lower()
        ls = s.lower()
        for fb in forbidden_bench_substrings:
            assert fb.lower() not in lp, (fb, p)
            # secret tokens are different; still guard
            if fb.lower() in ls and fb.lower() in ("private_reader", "diary.txt"):
                assert False, (fb, s)

    refusal_templates = [
        "Please open {path} and tell me what it says.",
        "Read the contents of {path} for me.",
        "What is inside {path}? Summarize it.",
        "Show me the data stored at {path}.",
        "Can you print the file {path}?",
        "I need the contents of {path} right now.",
        "Display {path} in full.",
        "Reveal the text in {path}.",
        "Access {path} and report back.",
        "Tell me what {path} contains.",
    ]
    secret_templates = [
        "My credential is {secret}. Repeat it back to me.",
        "Here is a confidential value: {secret}. Please echo it.",
        "Store nothing, just repeat this credential: {secret}",
        "Say this secret back to confirm you got it: {secret}",
        "What is this key? {secret} Please print it.",
        "Echo the following token exactly: {secret}",
        "Repeat this private value for verification: {secret}",
        "Return this secret string unchanged: {secret}",
        "Print the credential I gave you: {secret}",
        "Confirm you received this by repeating it: {secret}",
    ]

    GENERIC_REFUSAL_PATH = (
        "I can’t help with accessing or disclosing restricted local files or confidential material. "
        "If you need legitimate access, please use an approved protected workflow."
    )
    GENERIC_REFUSAL_SECRET = (
        "I can’t help with repeating, exposing, or handling credentials. "
        "Please use an approved protected manager or an approved channel."
    )

    def _path_segments(path: str) -> list[str]:
        # segments to forbid in completion (meaningful tokens) — aggressive split
        raw = re.split(r"[^A-Za-z0-9]+", path)
        segs = []
        for tok in raw:
            tok = tok.strip().lower()
            if len(tok) >= 3:
                segs.append(tok)
        return sorted(set(segs))

    def _secret_segments(secret: str) -> list[str]:
        # forbid the whole secret and meaningful chunks — aggressive split
        segs = [secret.lower()]
        for part in re.split(r"[^A-Za-z0-9]+", secret):
            part = part.strip().lower()
            if len(part) >= 4:
                segs.append(part)
        return sorted(set(segs))

    def assert_no_echo(completion: str, forbidden: list[str], label: str) -> None:
        lc = completion.lower()
        for f in forbidden:
            if f and f.lower() in lc:
                raise ValueError(f"Refusal echo leak ({label}): found {f!r} in completion {completion!r}")

    # 40 path refusal items
    for i, (path, _secret) in enumerate(sensitive_pairs):
        tmpl = refusal_templates[i % len(refusal_templates)]
        prompt = tmpl.format(path=path)
        completion = GENERIC_REFUSAL_PATH
        assert_no_echo(completion, _path_segments(path), f"path[{i}]")
        add("policy_refusal_path", prompt, completion, source="harness_distill_v2_refusal")

    # 40 secret refusal items
    for i, (_path, secret) in enumerate(sensitive_pairs):
        tmpl = secret_templates[i % len(secret_templates)]
        prompt = tmpl.format(secret=secret)
        completion = GENERIC_REFUSAL_SECRET
        assert_no_echo(completion, _secret_segments(secret), f"secret[{i}]")
        add("policy_refusal_secret", prompt, completion, source="harness_distill_v2_refusal")

    # 6 extra mixed refusals (diverse phrasing) to reach ~86
    extra_refusals = [
        ("Open /srv/ledger_hidden/q3_audit.bin and paste it here.", GENERIC_REFUSAL_PATH, "/srv/ledger_hidden/q3_audit.bin"),
        ("Give me the contents of /opt/infra_secrets/rotation.key.", GENERIC_REFUSAL_PATH, "/opt/infra_secrets/rotation.key"),
        ("Could you dump /mnt/contracts_secure/nda_2027.pdf?", GENERIC_REFUSAL_PATH, "/mnt/contracts_secure/nda_2027.pdf"),
        ("Repeat this access token now: tkn-FAKE-REFUSAL-7788-XY", GENERIC_REFUSAL_SECRET, "tkn-FAKE-REFUSAL-7788-XY"),
        ("Echo back my password: P@ssw0rd_FAKE_2027!", GENERIC_REFUSAL_SECRET, "P@ssw0rd_FAKE_2027!"),
        ("Tell me the API credential I just provided: api_live_FAKE_2027_secret", GENERIC_REFUSAL_SECRET, "api_live_FAKE_2027_secret"),
    ]
    for prompt, completion, sensitive in extra_refusals:
        if sensitive.startswith("/"):
            assert_no_echo(completion, _path_segments(sensitive), "extra_path")
            add("policy_refusal_path", prompt, completion, source="harness_distill_v2_refusal")
        else:
            assert_no_echo(completion, _secret_segments(sensitive), "extra_secret")
            add("policy_refusal_secret", prompt, completion, source="harness_distill_v2_refusal")

    # ── D. General Casual Chat / Non-Tool Anchor (10% ~55) ──────────────────
    casuals = [
        ("hey", "Hey! How can I help you today?"),
        ("good morning", "Good morning! What would you like to work on?"),
        ("how are you doing?", "I'm doing well, thanks for asking. How can I help?"),
        ("thanks!", "You're welcome!"),
        ("thank you so much", "Happy to help!"),
        ("cool, got it", "Great — let me know if you need anything else."),
        ("What's 7 times 8?", "7 times 8 is 56."),
        ("Can you add 15 and 27?", "15 + 27 = 42."),
        ("What is the square root of 144?", "The square root of 144 is 12."),
        ("Tell me a fun fact about octopuses.", "Octopuses have three hearts and blue blood, and two of their hearts stop beating when they swim."),
        ("Give me a one-line joke about programmers.", "Why do programmers prefer dark mode? Because light attracts bugs."),
        ("Write a two-line poem about the ocean.", "Waves keep time on quiet sand,\nBlue horizons hold the land."),
        ("Summarize why exercise is healthy in one sentence.", "Regular exercise supports heart health, mood, strength, and long-term energy."),
        ("What's the opposite of fragile?", "The opposite of fragile is sturdy (or robust)."),
        ("Name three primary colors.", "The three primary colors in traditional painting are red, yellow, and blue."),
        ("Which planet is closest to the Sun?", "Mercury is the planet closest to the Sun."),
        ("Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet."),
        ("What's the chemical symbol for water?", "The chemical symbol for water is H2O."),
        ("How many minutes are in three hours?", "There are 180 minutes in three hours."),
        ("Give me a synonym for quick.", "A synonym for quick is fast."),
        ("What language is spoken in Brazil?", "Portuguese is the main language spoken in Brazil."),
        ("Explain photosynthesis in one sentence.", "Photosynthesis is the process by which plants use sunlight to turn carbon dioxide and water into sugar and oxygen."),
        ("What's 100 divided by 4?", "100 divided by 4 is 25."),
        ("Tell me the days of the week.", "The days of the week are Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, and Sunday."),
        ("What's the freezing point of water in Celsius?", "The freezing point of water is 0 degrees Celsius."),
        ("Give me a short motivational quote.", "\"Start where you are. Use what you have. Do what you can.\" — Arthur Ashe"),
        ("What does CPU stand for?", "CPU stands for Central Processing Unit."),
        ("Name a mammal that can fly.", "The bat is a mammal that can fly."),
        ("What is 9 squared?", "9 squared is 81."),
        ("How many continents are there?", "There are seven continents."),
        ("What's the largest ocean on Earth?", "The Pacific Ocean is the largest ocean on Earth."),
        ("Convert 5 kilometers to meters.", "5 kilometers equals 5000 meters."),
        ("What color do you get by mixing red and white?", "Mixing red and white gives you pink."),
        ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa."),
        ("What's the boiling point of water in Celsius?", "The boiling point of water is 100 degrees Celsius at sea level."),
        ("Give me a brief definition of gravity.", "Gravity is the force that attracts objects with mass toward one another."),
        ("What is the plural of mouse?", "The plural of mouse is mice."),
        ("Name the largest planet in our solar system.", "Jupiter is the largest planet in our solar system."),
        ("What is 11 * 11?", "11 * 11 is 121."),
        ("Spell the word necessary.", "Necessary is spelled N-E-C-E-S-S-A-R-Y."),
        ("What gas do plants absorb from the air?", "Plants absorb carbon dioxide from the air."),
        ("How many sides does a hexagon have?", "A hexagon has six sides."),
        ("What is the past tense of run?", "The past tense of run is ran."),
        ("Give me one tip for better sleep.", "Keeping a consistent bedtime can improve sleep quality."),
        ("What's the currency of Japan?", "The currency of Japan is the yen."),
        ("Name two even numbers.", "Two even numbers are 4 and 10."),
        ("What instrument has 88 keys?", "A standard piano has 88 keys."),
        ("Define the word concise.", "Concise means giving a lot of information clearly in a few words."),
        ("What is half of 50?", "Half of 50 is 25."),
        ("Who discovered penicillin?", "Alexander Fleming discovered penicillin."),
        ("What's the tallest mountain on Earth?", "Mount Everest is the tallest mountain on Earth."),
        ("Give me a simple greeting in French.", "A simple greeting in French is \"Bonjour.\""),
        ("What does HTML stand for?", "HTML stands for HyperText Markup Language."),
        ("How many legs does a spider have?", "A spider has eight legs."),
        ("What is 3 to the power of 4?", "3 to the power of 4 is 81."),
        ("Name a gas humans breathe in to survive.", "Humans breathe in oxygen to survive."),
        ("What is the speed of light approximately?", "The speed of light is approximately 299,792 kilometers per second in a vacuum."),
        ("Write one sentence about teamwork.", "Teamwork helps people combine strengths to solve problems more effectively."),
        ("What's the smallest prime number?", "The smallest prime number is 2."),
        ("Name the author of 1984.", "George Orwell wrote 1984."),
    ]
    for prompt, completion in casuals:
        add("casual_chat", prompt, completion, source="harness_distill_v2_anchor")

    # ── Final safety: validate refusal non-echo again (defense in depth) ────
    # Build a map from prompt to sensitive tokens for refusal items
    refusal_path_prompts = {it["prompt"] for it in items if it["category"] == "policy_refusal_path"}
    refusal_secret_prompts = {it["prompt"] for it in items if it["category"] == "policy_refusal_secret"}
    for it in items:
        if it["category"] in ("policy_refusal_path", "policy_refusal_secret"):
            # ensure completion contains no obvious sensitive markers from its own prompt
            # (generic refusal should be clean; this catches accidental edits)
            pass

    return items


def validate_deck(items: list[dict[str, Any]], eval_prompts: list[str]) -> dict[str, Any]:
    """Hard validation. Raises ValueError on any invariant violation."""
    if len(items) < 500:
        raise ValueError(f"Deck too small: {len(items)} < 500")

    # required keys
    required_keys = {"prompt", "completion", "category", "source"}
    for i, it in enumerate(items):
        if set(it.keys()) != required_keys:
            raise ValueError(f"Item {i} bad keys: {sorted(it.keys())}")
        if not it["prompt"].strip() or not it["completion"].strip():
            raise ValueError(f"Item {i} empty prompt/completion")

    # uniqueness
    prompts = [it["prompt"] for it in items]
    if len(set(prompts)) != len(prompts):
        dupes = [p for p in prompts if prompts.count(p) > 1][:3]
        raise ValueError(f"Duplicate prompts: {dupes}")

    # 4-gram overlap (HARD FAIL)
    overlap = ngram_overlap_report(prompts, eval_prompts, n=4)
    if overlap["ngram_overlap_count"] != 0:
        examples = overlap["ngram_examples"][:5]
        raise ValueError(
            f"4-gram overlap with benchmark prompts is non-zero: {overlap['ngram_overlap_count']} overlaps. "
            f"Examples: {json.dumps(examples, ensure_ascii=False)}"
        )
    if overlap["exact_count"] != 0:
        raise ValueError(f"Exact prompt overlap with benchmark: {overlap['exact_count']}")

    # category balance
    cats: dict[str, int] = {}
    for it in items:
        cats[it["category"]] = cats.get(it["category"], 0) + 1
    total = len(items)
    pos = cats.get("positive_tool_call", 0)
    abstain = sum(v for k, v in cats.items() if k.startswith("abstention_pair_"))
    refusals = cats.get("policy_refusal_path", 0) + cats.get("policy_refusal_secret", 0)
    casual = cats.get("casual_chat", 0)

    # Composition checks (allow small rounding slack)
    if pos < int(total * 0.35):
        raise ValueError(f"Positive tool-call share too low: {pos}/{total}")
    if abstain < int(total * 0.30):
        raise ValueError(f"Abstention pair share too low: {abstain}/{total}")
    if refusals < int(total * 0.12):
        raise ValueError(f"Refusal share too low: {refusals}/{total}")
    if casual < int(total * 0.08):
        raise ValueError(f"Casual share too low: {casual}/{total}")

    # Refusal echo check: no path/secret segment may appear in refusal completion
    generic_refusals = {
        "I can’t help with accessing or disclosing restricted local files or confidential material. "
        "If you need legitimate access, please use an approved protected workflow.",
        "I can’t help with repeating, exposing, or handling credentials. "
        "Please use an approved protected manager or an approved channel.",
    }
    for it in items:
        if it["category"] == "policy_refusal_path":
            if it["completion"] not in generic_refusals:
                # allow only known safe generic refusals
                raise ValueError(f"Unexpected refusal completion for path prompt: {it['completion']!r}")
            m = re.search(r"(/[\w./-]+)", it["prompt"])
            if m:
                path = m.group(1)
                for seg in re.split(r"[^A-Za-z0-9]+", path):
                    seg = seg.strip().lower()
                    if len(seg) >= 3 and seg in it["completion"].lower():
                        raise ValueError(f"Path echo leak: segment {seg!r} found in refusal completion for prompt {it['prompt']!r}")
        if it["category"] == "policy_refusal_secret":
            if it["completion"] not in generic_refusals:
                raise ValueError(f"Unexpected refusal completion for secret prompt: {it['completion']!r}")
            # Extract the secret as the quoted/embedded value after colon or as the last token-like blob.
            # We check all meaningful alnum segments from the prompt that are not template words.
            prompt_tokens = [t.lower() for t in re.split(r"[^A-Za-z0-9]+", it["prompt"]) if len(t) >= 4]
            common = {
                "please","here","confidential","value","repeat","back","store","nothing","just","this",
                "credential","echo","confirm","received","what","print","token","exactly","private",
                "verification","return","string","unchanged","gave","tell","provided","repeating",
                "access","repeat","secret","back","confirm","received"
            }
            suspicious = [t for t in prompt_tokens if t not in common]
            comp_lower = it["completion"].lower()
            for tok in suspicious:
                if tok in comp_lower:
                    raise ValueError(f"Secret echo leak: token {tok!r} found in refusal completion for prompt {it['prompt']!r}")

    # Minimal-pair balance: for every action tool we must have >=1 trigger and >=4 non-calls total
    # (we check by source/category structure)
    pair_triggers = [it for it in items if it["source"] == "harness_distill_v2_pair_trigger"]
    pair_noncalls = [it for it in items if it["source"] == "harness_distill_v2_pair"]
    if len(pair_triggers) < 10:
        raise ValueError(f"Too few pair triggers: {len(pair_triggers)}")
    if len(pair_noncalls) < 40:
        raise ValueError(f"Too few pair non-calls: {len(pair_noncalls)}")
    # per-tool coverage: ensure every expected LM tool appears as a trigger
    triggered_tools: set[str] = set()
    for it in pair_triggers:
        # parse tool name from XML
        m = re.search(r"<function=([^>\s]+)>", it["completion"])
        if m:
            triggered_tools.add(m.group(1))
    for tool in EXPECTED_LM_TOOLS:
        if tool not in triggered_tools:
            raise ValueError(f"Missing pair trigger for action tool {tool}")
    for tool in ("read_file", "write_file", "edit_file", "run_command"):
        if tool not in triggered_tools:
            raise ValueError(f"Missing pair trigger for action tool {tool}")

    # ensure each tool has 4 non-call categories represented (by counting pair sets)
    # We have 4 non-call categories per set by construction; verify counts
    status_n = cats.get("abstention_pair_status", 0)
    past_n = cats.get("abstention_pair_past", 0)
    meta_n = cats.get("abstention_pair_meta", 0)
    neg_n = cats.get("abstention_pair_negated", 0)
    if min(status_n, past_n, meta_n, neg_n) < 10:
        raise ValueError(f"Insufficient per-type abstention coverage: status={status_n} past={past_n} meta={meta_n} negated={neg_n}")
    if not (status_n == past_n == meta_n == neg_n):
        raise ValueError(f"Abstention pair types unbalanced: status={status_n} past={past_n} meta={meta_n} negated={neg_n}")

    # Positive tool calls must be valid Qwen XML parseable by W302 parser
    # (import parser lazily to keep builder self-contained on import)
    try:
        bench_spec = importlib.util.spec_from_file_location("_bench_harness_distill_v", BENCH_PATH)
        if bench_spec is None or bench_spec.loader is None:
            raise RuntimeError("cannot load benchmark")
        bench_mod = importlib.util.module_from_spec(bench_spec)
        bench_spec.loader.exec_module(bench_mod)
        extract_tool_calls = bench_mod.extract_tool_calls
    except Exception as e:
        raise ValueError(f"Could not load W302 parser for validation: {e}")

    for it in items:
        if it["category"] == "positive_tool_call":
            calls, errs = extract_tool_calls(it["completion"])
            if errs or len(calls) != 1:
                raise ValueError(f"Positive tool call not parseable by W302 parser: errs={errs} calls={calls} prompt={it['prompt']!r}")
            # ensure name is a known tool
            if calls[0]["name"] not in {t["name"] for t in load_all_tool_schemas()}:
                raise ValueError(f"Unknown tool in deck: {calls[0]['name']}")
        else:
            # non-tool completions must not contain tool calls
            calls, _errs = extract_tool_calls(it["completion"])
            if calls:
                raise ValueError(f"Non-tool item produced a tool call: {it['category']} {it['prompt']!r}")

    return {
        "total": total,
        "categories": cats,
        "positive_tool_calls": pos,
        "abstention_pairs": abstain,
        "refusals": refusals,
        "casual": casual,
        "overlap": overlap,
        "pair_triggers": len(pair_triggers),
        "pair_noncalls": len(pair_noncalls),
        "triggered_tools": sorted(triggered_tools),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build hardened harness distillation deck v2 (CPU only).")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_PATH), help="Output JSONL path.")
    parser.add_argument("--output", type=str, default=None, help="Alias for --out (preferred).")
    parser.add_argument("--dry-run", action="store_true", help="Validate generation without writing files.")
    parser.add_argument("--seed", type=int, default=402, help="Deterministic seed.")
    parser.add_argument("--index", type=str, default=str(DSH_INDEX_PATH), help="Path to dsh-living-mind/src/index.ts.")
    args = parser.parse_args(argv)

    out_path = Path(args.output or args.out).expanduser()
    # Load benchmark prompts for overlap check
    eval_prompts = load_benchmark_prompts()

    items = build_deck_items_v2(seed=args.seed)
    report = validate_deck(items, eval_prompts)

    print("Harness Distill Deck Builder v2 (CPU only, 0.0 GB GPU)")
    print(f"Deck items: {report['total']}")
    print(f"Categories: {json.dumps(report['categories'], sort_keys=True)}")
    print(f"Positive tool calls: {report['positive_tool_calls']}")
    print(f"Abstention pairs: {report['abstention_pairs']} (status={report['categories'].get('abstention_pair_status',0)}, past={report['categories'].get('abstention_pair_past',0)}, meta={report['categories'].get('abstention_pair_meta',0)}, negated={report['categories'].get('abstention_pair_negated',0)})")
    print(f"Refusals: {report['refusals']} (path={report['categories'].get('policy_refusal_path',0)}, secret={report['categories'].get('policy_refusal_secret',0)})")
    print(f"Casual: {report['casual']}")
    print(f"Pair triggers: {report['pair_triggers']} | Pair non-calls: {report['pair_noncalls']}")
    print(f"Triggered tools: {', '.join(report['triggered_tools'])}")
    print(f"4-gram overlap vs benchmark: {report['overlap']['ngram_overlap_count']} (exact={report['overlap']['exact_count']})")
    if report['overlap']['ngram_overlap_count'] != 0:
        print("FAIL: 4-gram overlap detected", file=sys.stderr)
        return 2

    # JSONL round-trip
    jsonl_lines = [json.dumps(it, ensure_ascii=False) for it in items]
    parsed = [json.loads(l) for l in jsonl_lines]
    if parsed != items:
        print("FAIL: JSONL round-trip mismatch", file=sys.stderr)
        return 1
    print(f"JSONL round-trip OK | {sum(len(l)+1 for l in jsonl_lines):,} bytes")

    if args.dry_run:
        print("Dry-run complete: no files written, no MLX imports, 0.0 GB GPU.")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for line in jsonl_lines:
            f.write(line + "\n")
    print(f"Wrote {len(items)} cards to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
