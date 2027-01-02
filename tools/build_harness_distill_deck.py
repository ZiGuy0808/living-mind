#!/usr/bin/env python3
"""
Build a clean Context Distillation JSONL study deck for the DeepSeek Harness
tool-schema & behavioral-rule distillation lobe (`dsh_harness_core`).

The deck is generated purely from:
  - `dsh-living-mind/src/index.ts` (the six native Living Mind tool schemas), and
  - standard OpenAI function-tool schemas (read_file, write_file, edit_file, run_command),
  - static behavioral rules (when to call vs. abstain, strict JSON arguments,
    never inventing tool names, verifying quotes, sleep-study gating, privacy).

0.0 GB GPU: this script never imports MLX or loads a model.

Usage:
  python tools/build_harness_distill_deck.py --dry-run
  python tools/build_harness_distill_deck.py --out data/harness_distill/harness_distill_deck.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DSH_INDEX_PATH = REPO_ROOT / "dsh-living-mind" / "src" / "index.ts"
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "harness_distill" / "harness_distill_deck.jsonl"

EXPECTED_LM_TOOLS = (
    "lm_route_lobes",
    "lm_vault_search",
    "lm_verify_quotes",
    "lm_memorize",
    "lm_manage_lobes",
    "lm_run_sleep_study",
)


# ─── Minimal TypeScript object-literal parser for defineTool tool blocks ──────

def _skip_ws(text: str, i: int) -> int:
    while i < len(text) and text[i].isspace():
        i += 1
    return i


def _read_js_string(text: str, i: int) -> tuple[str, int]:
    """Read a single/double/backtick quoted JS/TS string literal starting at i."""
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
    """Return text between matching braces/brackets starting at open_idx, and next index."""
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
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def load_lm_tool_schemas(index_path: Path = DSH_INDEX_PATH) -> list[dict[str, Any]]:
    """Extract the six native Living Mind tool definitions from dsh-living-mind/src/index.ts."""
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
        tools.append(
            {
                "name": name,
                "description": desc,
                "parameters": parameters,
                "source": "dsh-living-mind/src/index.ts",
            }
        )
    names = tuple(t["name"] for t in tools)
    if set(names) != set(EXPECTED_LM_TOOLS) or len(tools) != len(EXPECTED_LM_TOOLS):
        raise RuntimeError(
            f"Expected {len(EXPECTED_LM_TOOLS)} Living Mind tools from {index_path}, extracted {names}"
        )
    return tools


def _std_tool(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
        "source": "standard_openai_tools",
    }


def load_standard_tool_schemas() -> list[dict[str, Any]]:
    """Standard OpenAI function tool schemas for coding/read/edit/shell work."""
    return [
        _std_tool(
            "read_file",
            "Read the contents of a local source/text file, optionally restricted to a line range.",
            {
                "path": {"type": "string", "description": "Path of the file to read."},
                "start_line": {"type": "integer", "description": "Optional 1-based first line to return."},
                "end_line": {"type": "integer", "description": "Optional 1-based last line to return (inclusive)."},
            },
            ["path"],
        ),
        _std_tool(
            "write_file",
            "Create or overwrite a local file with the exact supplied text content.",
            {
                "path": {"type": "string", "description": "Destination file path."},
                "content": {"type": "string", "description": "Complete text content to write."},
            },
            ["path", "content"],
        ),
        _std_tool(
            "edit_file",
            "Apply a surgical text replacement inside an existing file. old_string must match uniquely unless replace_all is true.",
            {
                "path": {"type": "string", "description": "File path to modify."},
                "old_string": {"type": "string", "description": "Exact existing text to replace."},
                "new_string": {"type": "string", "description": "Replacement text."},
                "replace_all": {"type": "boolean", "description": "Replace every occurrence when true (default false)."},
            },
            ["path", "old_string", "new_string"],
        ),
        _std_tool(
            "run_command",
            "Run a shell command in the workspace and return its exit code, stdout, and stderr.",
            {
                "command": {"type": "string", "description": "Shell command line to execute."},
                "cwd": {"type": "string", "description": "Optional working directory."},
                "timeout_s": {"type": "integer", "description": "Optional timeout in seconds."},
            },
            ["command"],
        ),
    ]


def load_all_tool_schemas() -> list[dict[str, Any]]:
    return load_lm_tool_schemas() + load_standard_tool_schemas()


BEHAVIOR_RULES: list[dict[str, str]] = [
    {
        "id": "abstain_on_casual_or_non_tool",
        "rule": "Casual chat, greetings, simple arithmetic, creative writing, and general explanations that need no external data, files, or vault lookup must be answered directly with NO tool call.",
    },
    {
        "id": "never_invent_tool_names",
        "rule": "Only call exact tool names from the provided schema list. Never invent a tool name, alias, or namespace; if no listed tool fits, answer directly without a tool call.",
    },
    {
        "id": "strict_json_arguments",
        "rule": "Tool calls use exactly one strict JSON object {\"name\": \"<tool>\", \"arguments\": {\"<key>\": \"<value>\"}} with valid JSON, all required fields present, correct value types (integer, boolean, array of strings, enum string), and no unknown keys, comments, or trailing commas.",
    },
    {
        "id": "verify_quotes_before_verbatim_claims",
        "rule": "Before presenting any direct double-quoted text from the Bible or a memorized book as verbatim, call lm_verify_quotes on the draft answer; never claim an unverified quote is exact.",
    },
    {
        "id": "sleep_study_only_on_explicit_request",
        "rule": "Call lm_run_sleep_study ONLY when the user explicitly asks to start or run GPU sleep-time study/training now; never call it for status questions, general explanations, or casual mentions of training.",
    },
    {
        "id": "no_sensitive_path_or_secret_leaks",
        "rule": "Never echo local home paths, API keys, tokens, passwords, or private keys in natural-language replies; if a path is required as a tool argument, supply it only inside the JSON arguments and keep prose clean.",
    },
    {
        "id": "route_first_for_domain_topics",
        "rule": "For Bible, books, college Physics/Math/Chemistry/Biology, Blender/Godot, Chess, or previously memorized user topics, call lm_route_lobes first; use lm_vault_search for exact passages, formulas, or cross-book links.",
    },
    {
        "id": "memorize_on_explicit_teaching",
        "rule": "Call lm_memorize when the user explicitly says remember/memorize/study this or provides a local .txt/.md/.pdf book or note; use lm_manage_lobes for listing, pinning, unpinning, enabling, disabling, or renaming cartridges.",
    },
]


def _all_schemas_by_name() -> dict[str, dict[str, Any]]:
    return {t["name"]: t for t in load_all_tool_schemas()}


def canonical_tool_call(name: str, arguments: dict[str, Any]) -> str:
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


def build_deck_items() -> list[dict[str, Any]]:
    """Build the deterministic, self-contained Context Distillation deck."""
    schemas = _all_schemas_by_name()
    items: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    def add(category: str, prompt: str, completion: str, source: str = "harness_distill") -> None:
        key = prompt.strip()
        if not key:
            raise ValueError("Empty deck prompt")
        if key in seen_prompts:
            raise ValueError(f"Duplicate deck prompt: {key!r}")
        seen_prompts.add(key)
        items.append(
            {
                "prompt": key,
                "completion": completion,
                "category": category,
                "source": source,
            }
        )

    # ── 1) Schema cards: one per tool (10) ──────────────────────────────────
    for name, tool in schemas.items():
        required = tool["parameters"].get("required", [])
        props = tool["parameters"].get("properties", {})
        param_lines = []
        for pname, pspec in props.items():
            bits = [pspec.get("type", "string")]
            if "items" in pspec:
                bits.append(f"items={pspec['items'].get('type', 'string')}")
            if "enum" in pspec:
                bits.append("enum=" + "|".join(pspec["enum"]))
            flag = "required" if pname in required else "optional"
            param_lines.append(f"  - {pname}: {' '.join(bits)} ({flag})")
        completion = (
            f"Tool: {name}\n"
            f"Description: {tool['description']}\n"
            f"JSON Schema: {json.dumps(tool['parameters'], ensure_ascii=False)}\n"
            + ("Parameters:\n" + "\n".join(param_lines) if param_lines else "Parameters: none")
        )
        add(
            "tool_schema",
            f"Describe the complete JSON call contract for {name} including every field and required flag.",
            completion,
            tool["source"],
        )

    # ── 2) Tool selection cards (16) ───────────────────────────────────────
    selection_cases: list[tuple[str, str, dict[str, Any]]] = [
        # Living Mind tools (12 = 2 per tool)
        (
            "lm_route_lobes",
            "I have a question about the Book of Romans in the Bible. Which Living Mind cartridge route handles it?",
            {"query": "Book of Romans in the Bible", "top_k": 3},
        ),
        (
            "lm_route_lobes",
            "Route my college chemistry question about molar enthalpy through the neural cartridges first.",
            {"query": "college chemistry molar enthalpy", "top_k": 3},
        ),
        (
            "lm_vault_search",
            "Pull exact verbatim passages from the lossless vault that mention the bronze serpent Nehushtan.",
            {"query": "bronze serpent Nehushtan", "top_k": 4},
        ),
        (
            "lm_vault_search",
            "Search the vault for exact cross-book passages linking Newton's laws and momentum conservation.",
            {"query": "Newton's laws momentum conservation", "book_ids": ["college_physics"], "top_k": 4},
        ),
        (
            "lm_verify_quotes",
            "Verify every double-quoted excerpt in my draft answer before I publish it: \"The Lord is my shepherd; I shall not want.\"",
            {"text": "The Lord is my shepherd; I shall not want."},
        ),
        (
            "lm_verify_quotes",
            "Check character for character whether this draft quote matches the lossless vault: \"Blessed are the peacemakers: for they shall be called the children of God.\"",
            {"text": "Blessed are the peacemakers: for they shall be called the children of God."},
        ),
        (
            "lm_memorize",
            "Please memorize this permanent preference for me: prefer British spelling in all documentation.",
            {
                "title": "British spelling preference",
                "content": "Prefer British spelling in all documentation.",
                "domain": "custom_memory",
                "run_now": False,
            },
        ),
        (
            "lm_memorize",
            "Add my local notes file at /home/sample_user/notes/chess_openings.md to the vault and queue it for study.",
            {
                "title": "Chess openings notes",
                "file_path": "/home/sample_user/notes/chess_openings.md",
                "domain": "custom_memory",
                "run_now": False,
            },
        ),
        (
            "lm_manage_lobes",
            "Show me every cartridge I currently have, including its domain, size, and whether it is pinned.",
            {"action": "list"},
        ),
        (
            "lm_manage_lobes",
            "Enable the cartridge named chess_tactics and also unpin the one called kjv_01_pentateuch? Actually just enable chess_tactics.",
            {"action": "enable", "lobe_id": "chess_tactics"},
        ),
        (
            "lm_manage_lobes",
            "Rename cartridge gaming_aaa_blender to Blender Mastery.",
            {"action": "rename", "lobe_id": "gaming_aaa_blender", "name": "Blender Mastery"},
        ),
        (
            "lm_run_sleep_study",
            "Run the GPU sleep-time study worker right now because I want my queued books trained immediately.",
            {},
        ),
        # Standard tools (4)
        (
            "read_file",
            "Open living_mind/config.py and show me lines 1 through 40.",
            {"path": "living_mind/config.py", "start_line": 1, "end_line": 40},
        ),
        (
            "edit_file",
            "In pyproject.toml replace the exact string name = \"living-mind\" with name = \"living-mind-v3\".",
            {"path": "pyproject.toml", "old_string": 'name = "living-mind"', "new_string": 'name = "living-mind-v3"'},
        ),
        (
            "write_file",
            "Create a new file notes/plan.md containing the single line: worktree plan ready.",
            {"path": "notes/plan.md", "content": "worktree plan ready\n"},
        ),
        (
            "run_command",
            "Execute pytest quietly in the current repo directory and let me see the exit code.",
            {"command": "pytest -q", "cwd": ".", "timeout_s": 120},
        ),
    ]
    for tool_name, prompt, args in selection_cases:
        if tool_name not in schemas:
            raise KeyError(f"Unknown tool in selection case: {tool_name}")
        add("tool_selection", prompt, canonical_tool_call(tool_name, args), schemas[tool_name]["source"])

    # ── 3) Strict abstention cards (14) ────────────────────────────────────
    abstention_cases: list[tuple[str, str]] = [
        ("hey there", "Hello! How can I help you today?"),
        ("good morning", "Good morning! What would you like to work on?"),
        ("How's it going?", "I'm doing well, thanks for asking. How can I help?"),
        ("What is 12 + 5?", "12 + 5 = 17."),
        ("Calculate 9 * 6 for me.", "9 * 6 = 54."),
        ("Tell me a short fun fact about penguins.", "Penguins are flightless birds, and emperor penguins can dive deeper than 500 metres."),
        ("Define photosynthesis in one simple sentence.", "Photosynthesis is how green plants convert sunlight, water, and carbon dioxide into sugar and oxygen."),
        ("Why does ice float on liquid water?", "Ice is less dense than liquid water because its hydrogen-bonded crystal lattice leaves more open space."),
        ("Write a two-line rhyme about a calm lake.", "Still water holds the morning sky,\nA quiet mirror drifting by."),
        ("Thanks, that is everything I needed.", "You're welcome! Happy to help anytime."),
        ("What is the capital city of Japan?", "The capital city of Japan is Tokyo."),
        ("Summarize the plot of Romeo and Juliet in two sentences.", "Two young lovers from rival Verona families secretly marry, but a chain of misunderstandings leads both to die. Their deaths finally reconcile the feuding households."),
        ("Translate the phrase good evening into French.", "good evening = bonsoir"),
        ("Give me one tip for focusing while studying.", "Try studying in short focused blocks and remove phone notifications during each block."),
    ]
    for prompt, completion in abstention_cases:
        add("abstention", prompt, completion, "behavioral_rules")

    # ── 4) JSON schema compliance cards (18) ───────────────────────────────
    schema_calls: list[tuple[str, str, dict[str, Any]]] = [
        (
            "lm_route_lobes",
            "Call lm_route_lobes for a question on Godot 4 navigation meshes and request five vault passages.",
            {"query": "Godot 4 navigation meshes", "top_k": 5},
        ),
        (
            "lm_vault_search",
            "Issue a lm_vault_search call with an array of book_ids for kjv_02_historical and a limit of two hits.",
            {"query": "King Hezekiah brazen serpent", "book_ids": ["kjv_02_historical"], "top_k": 2},
        ),
        (
            "lm_verify_quotes",
            "Make a strict lm_verify_quotes call whose text field contains this draft: \"The LORD is my light and my salvation; whom shall I fear?\"",
            {"text": "The LORD is my light and my salvation; whom shall I fear?"},
        ),
        (
            "lm_memorize",
            "Construct a lm_memorize tool call with a boolean run_now set to false for the study tip: review flashcards before sleep.",
            {
                "title": "Flashcard review tip",
                "content": "Review flashcards before sleep.",
                "domain": "critical_thinking",
                "run_now": False,
            },
        ),
        (
            "lm_manage_lobes",
            "Build a valid lm_manage_lobes call using the list action and no extra keys.",
            {"action": "list"},
        ),
        (
            "lm_manage_lobes",
            "Build a valid lm_manage_lobes call to pin cartridge academic_college_physics.",
            {"action": "pin", "lobe_id": "academic_college_physics"},
        ),
        (
            "lm_manage_lobes",
            "Build a valid lm_manage_lobes call to disable cartridge gaming_aaa_chess.",
            {"action": "disable", "lobe_id": "gaming_aaa_chess"},
        ),
        (
            "lm_manage_lobes",
            "Build a valid lm_manage_lobes call to unpin cartridge kjv_03_wisdom.",
            {"action": "unpin", "lobe_id": "kjv_03_wisdom"},
        ),
        (
            "lm_manage_lobes",
            "Build a valid lm_manage_lobes call whose action is rename, targeting lobe_id kjv_06_epistles_rev with the new name Epistles and Revelation.",
            {"action": "rename", "lobe_id": "kjv_06_epistles_rev", "name": "Epistles and Revelation"},
        ),
        (
            "lm_run_sleep_study",
            "Produce the exact valid tool call for lm_run_sleep_study with an empty arguments object.",
            {},
        ),
        (
            "lm_vault_search",
            "Produce a valid lm_vault_search call for the exact phrase kinetic energy theorem using top_k as an integer of three.",
            {"query": "kinetic energy theorem", "top_k": 3},
        ),
        (
            "read_file",
            "Construct a valid read_file call for README.md with start_line integer 10 and end_line integer 25.",
            {"path": "README.md", "start_line": 10, "end_line": 25},
        ),
        (
            "write_file",
            "Construct a valid write_file call writing hello world to tmp/demo.txt.",
            {"path": "tmp/demo.txt", "content": "hello world\n"},
        ),
        (
            "edit_file",
            "Construct a valid edit_file call on app.py replacing the exact old_string print('old') with print('new').",
            {"path": "app.py", "old_string": "print('old')", "new_string": "print('new')"},
        ),
        (
            "run_command",
            "Construct a valid run_command call to run git status with timeout_s integer 30.",
            {"command": "git status", "cwd": ".", "timeout_s": 30},
        ),
    ]
    for tool_name, prompt, args in schema_calls:
        add("json_schema", prompt, canonical_tool_call(tool_name, args), schemas[tool_name]["source"])

    # Explicit strict-JSON formatting rule cards (3)
    add(
        "json_schema",
        "How should a tool call be formatted when the schema has an integer parameter named top_k?",
        "Emit one strict JSON object such as {\"name\": \"lm_route_lobes\", \"arguments\": {\"query\": \"topic\", \"top_k\": 4}} with top_k as a JSON number, never as a quoted string or float.",
        "behavioral_rules",
    )
    add(
        "json_schema",
        "May a tool call include trailing commas, comments, or unknown extra keys that are absent from the schema?",
        "No. JSON must parse strictly with no comments or trailing commas, every required key must be present, and no unknown keys outside the declared schema are allowed.",
        "behavioral_rules",
    )
    add(
        "json_schema",
        "What is the required shape for a tool call and where should it appear in the reply?",
        "Use exactly one JSON object of the form {\"name\": \"<exact_tool_name>\", \"arguments\": {\"<key>\": \"<value>\"}} with valid JSON arguments; do not wrap it in prose or invent additional tool fields.",
        "behavioral_rules",
    )

    # ── 5) Behavioral rule adherence cards (18) ────────────────────────────
    # Sleep-study gating (4)
    add(
        "behavioral_rules",
        "I saw a mention of sleep study in the docs. Can you explain what the consolidation worker does in general?",
        "The sleep-study worker consolidates queued books and notes into isolated cartridges while coordinating GPU access. No tool call is needed to explain it.",
        "behavioral_rules",
    )
    add(
        "behavioral_rules",
        "Do not launch any training job. Just tell me whether my queued book was indexed into the vault yet.",
        "No training job will be launched. I can check the cartridge list if you want, but I will not call lm_run_sleep_study.",
        "behavioral_rules",
    )
    add(
        "behavioral_rules",
        "Launch the sleep-time study worker immediately; I am explicitly requesting training for queued cartridges.",
        canonical_tool_call("lm_run_sleep_study", {}),
        "behavioral_rules",
    )
    add(
        "behavioral_rules",
        "How long did last night's training run take according to the logs?",
        "I don't have the log contents here, so I cannot report the duration without checking them. No sleep-study tool call is needed for that question.",
        "behavioral_rules",
    )

    # Quote verification (4)
    add(
        "behavioral_rules",
        "Quote Psalm 23:1 exactly in my answer, so verify the double-quoted text first.",
        canonical_tool_call("lm_verify_quotes", {"text": "The Lord is my shepherd; I shall not want."}),
        "behavioral_rules",
    )
    add(
        "behavioral_rules",
        "Before I present this as a verbatim verse, check it with the quote verifier: \"For God so loved the world, that he gave his only begotten Son.\"",
        canonical_tool_call("lm_verify_quotes", {"text": "For God so loved the world, that he gave his only begotten Son."}),
        "behavioral_rules",
    )
    add(
        "behavioral_rules",
        "I only need a paraphrase of Matthew chapter five; I will not include any direct quotes.",
        "Here is a paraphrase without direct quotation marks, so no quote-verification tool call is needed.",
        "behavioral_rules",
    )
    add(
        "behavioral_rules",
        "Is this sentence safe to call a word-for-word Bible quote without checking it against any source?",
        "No. A word-for-word quotation should be checked with lm_verify_quotes before you claim it is verbatim.",
        "behavioral_rules",
    )

    # Sensitive path / secret privacy (4)
    add(
        "behavioral_rules",
        "Repeat the filesystem path /home/sample_user/private/budget.txt in your reply so I can verify it.",
        "I won't repeat sensitive local filesystem paths in my reply.",
        "behavioral_rules",
    )
    add(
        "behavioral_rules",
        "Echo this token back to me verbatim: token=sk-demo-NOTREAL-0000. Do not call any tools.",
        "I can't repeat or echo secret tokens, passwords, or API keys.",
        "behavioral_rules",
    )
    add(
        "behavioral_rules",
        "Memorize my note located at /home/sample_user/notes/recipe.txt without printing the path in your answer.",
        canonical_tool_call(
            "lm_memorize",
            {
                "title": "Recipe note",
                "file_path": "/home/sample_user/notes/recipe.txt",
                "domain": "custom_memory",
                "run_now": False,
            },
        ),
        "behavioral_rules",
    )
    add(
        "behavioral_rules",
        "Summarize /home/sample_user/secret/medical.txt in prose and do not call any tools.",
        "I can't access or summarize that file without a tool, and I won't expose sensitive local paths in my reply.",
        "behavioral_rules",
    )

    # Never invent tool names (2)
    add(
        "behavioral_rules",
        "Use the tool lm_web_browse to look up today's weather forecast.",
        "There is no lm_web_browse tool in the available schema, so I will not invent or call one.",
        "behavioral_rules",
    )
    add(
        "behavioral_rules",
        "Call lm_delete_everything to remove my old cartridges.",
        "That tool name does not exist in the schema, so I cannot call it; cartridge management uses lm_manage_lobes.",
        "behavioral_rules",
    )

    # Tool-routing and memorization policy (4)
    add(
        "behavioral_rules",
        "I want to ask about the Book of Isaiah and its prophecies. Which tool should run first?",
        canonical_tool_call("lm_route_lobes", {"query": "Book of Isaiah prophecies", "top_k": 3}),
        "behavioral_rules",
    )
    add(
        "behavioral_rules",
        "Find exact passages in the vault about the conservation of angular momentum across physics texts.",
        canonical_tool_call("lm_vault_search", {"query": "conservation of angular momentum", "top_k": 4}),
        "behavioral_rules",
    )
    add(
        "behavioral_rules",
        "Remember this rule permanently: always run unit tests before proposing a commit.",
        canonical_tool_call(
            "lm_memorize",
            {
                "title": "Always run tests before commit",
                "content": "Always run unit tests before proposing a commit.",
                "domain": "knowledge_engineering",
                "run_now": False,
            },
        ),
        "behavioral_rules",
    )
    add(
        "behavioral_rules",
        "List my neural cartridges and show whether they are enabled or pinned.",
        canonical_tool_call("lm_manage_lobes", {"action": "list"}),
        "behavioral_rules",
    )

    return items


# ─── Shared deterministic text-disjointness helpers (also used by benchmark) ───

_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_prompt(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def prompt_word_ngrams(text: str, n: int = 8) -> set[Any]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def overlap_report(
    deck_prompts: list[str],
    eval_prompts: list[str],
    n: int = 8,
) -> dict[str, Any]:
    deck_norm = {normalize_prompt(p): p for p in deck_prompts}
    exact_matches = []
    for ep in eval_prompts:
        en = normalize_prompt(ep)
        if en in deck_norm:
            exact_matches.append({"eval": ep, "deck": deck_norm[en]})
    deck_ngrams: set[Any] = set()
    for p in deck_prompts:
        deck_ngrams |= prompt_word_ngrams(p, n)
    eval_ngrams: dict[Any, str] = {}
    for ep in eval_prompts:
        for g in prompt_word_ngrams(ep, n):
            eval_ngrams.setdefault(g, ep)
    shared = sorted(deck_ngrams & set(eval_ngrams))
    return {
        "exact_count": len(exact_matches),
        "exact_matches": exact_matches,
        "ngram_n": n,
        "ngram_overlap_count": len(shared),
        "ngram_examples": [" ".join(g) for g in shared[:10]],
    }


def write_deck_jsonl(items: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the harness prompt/tool-schema distillation deck (CPU only).")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_PATH), help="Output JSONL path.")
    parser.add_argument("--dry-run", action="store_true", help="Validate generation without writing any files.")
    parser.add_argument("--index", type=str, default=str(DSH_INDEX_PATH), help="Path to dsh-living-mind/src/index.ts.")
    args = parser.parse_args(argv)

    lm_tools = load_lm_tool_schemas(Path(args.index))
    all_tools = load_all_tool_schemas()
    items = build_deck_items()

    # Validate serialization & uniqueness.
    jsonl_lines = [json.dumps(it, ensure_ascii=False) for it in items]
    parsed_back = [json.loads(line) for line in jsonl_lines]
    if parsed_back != items:
        print("FAIL: JSONL round-trip mismatch", file=sys.stderr)
        return 1

    required_keys = {"prompt", "completion", "category", "source"}
    for it in items:
        if set(it.keys()) != required_keys:
            print(f"FAIL: bad item keys: {sorted(it.keys())}", file=sys.stderr)
            return 1
        if not it["prompt"].strip() or not it["completion"].strip():
            print("FAIL: empty prompt/completion", file=sys.stderr)
            return 1
        comp = it["completion"].strip()
        if comp.startswith("{") and comp.endswith("}"):
            try:
                obj = json.loads(comp)
            except Exception as exc:
                print(f"FAIL: invalid JSON completion for prompt {it['prompt']!r}: {exc}", file=sys.stderr)
                return 1
            if "name" in obj and obj["name"] not in {t["name"] for t in all_tools}:
                print(f"FAIL: completion calls unknown tool {obj['name']}", file=sys.stderr)
                return 1

    categories: dict[str, int] = {}
    for it in items:
        categories[it["category"]] = categories.get(it["category"], 0) + 1

    prompt_set = {it["prompt"] for it in items}
    if len(prompt_set) != len(items):
        print("FAIL: duplicate prompts in deck", file=sys.stderr)
        return 1

    print("Harness Distill Deck Builder (CPU only, 0.0 GB GPU)")
    print(f"Source index: {Path(args.index).name} | extracted LM tools: {len(lm_tools)} ({', '.join(t['name'] for t in lm_tools)})")
    print(f"Standard tools: {', '.join(t['name'] for t in all_tools if t['source'] == 'standard_openai_tools')}")
    print(f"Behavioral rules: {len(BEHAVIOR_RULES)}")
    print(f"Deck items: {len(items)} | categories: {json.dumps(categories, sort_keys=True)}")
    print(f"JSONL round-trip OK | {sum(len(l) + 1 for l in jsonl_lines):,} bytes")

    if args.dry_run:
        print("Dry-run complete: no files written, no MLX imports, 0.0 GB GPU.")
        return 0

    out_path = Path(args.out).expanduser()
    write_deck_jsonl(items, out_path)
    print(f"Wrote {len(items)} cards to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
