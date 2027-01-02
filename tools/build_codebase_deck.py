#!/usr/bin/env python3
"""Build a JSONL active-recall study deck from a local Python/JS/Shell repository.

Pure standard library: parse Python with ``ast``, analyze JavaScript/TypeScript
and shell sources with lightweight text analysis, and never import the analyzed
code (or MLX).  Cards are emitted in forward + reverse directions and passed
through a strict anti-leak filter against the held-out architecture questions
when a local benchmark file is present.

Usage:
    python tools/build_codebase_deck.py --dry-run
    python tools/build_codebase_deck.py --repo-path . --out results/deck.jsonl
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import posixpath
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent

PYTHON_SUFFIXES = {".py"}
JS_SUFFIXES = {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"}
SHELL_SUFFIXES = {".sh", ".bash", ".zsh"}
CODE_SUFFIXES = PYTHON_SUFFIXES | JS_SUFFIXES | SHELL_SUFFIXES

SKIP_DIR_NAMES = {
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "dist",
    "build",
    "swarm",
    "data_factory",
    "frontier_logs",
    ".pids",
}
# Internal path of the held-out architecture benchmark (never analyzed/indexed).
_EXCLUDED_REL_PATHS = {("benchmarks", "bench_codebase_arch.py")}
_BENCHMARK_PARTS = ("benchmarks", "bench_codebase_arch.py")
_PRIVATE_MARKERS = ("frontier_logs", "bench_codebase_arch.py")

_HTTP_METHODS = {"get", "post", "put", "delete", "patch", "head", "options", "websocket"}
_CONST_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")
_NGRAM_SIZE = 10


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _clean_ws(text: Any) -> str:
    return " ".join(str(text).split())


def _truncate(text: str, limit: int) -> str:
    text = _clean_ws(text)
    if len(text) <= limit:
        return text
    cut = text[: max(0, limit - 1)].rstrip()
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut + "…"


def _safe_quote(text: str) -> str:
    return _clean_ws(text).replace('"', "'")


def normalize_text(text: str) -> str:
    """Lowercase alphanumeric normalization used for prompt matching and n-grams."""
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def _ngrams(text: str, n: int = _NGRAM_SIZE) -> set[tuple[str, ...]]:
    toks = normalize_text(text).split()
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _is_skipped_dir(name: str) -> bool:
    if name in SKIP_DIR_NAMES:
        return True
    if name.startswith("data"):
        return True
    return name.startswith(".") and name not in {".", ".."}


def _is_excluded_rel(rel_parts: tuple[str, ...]) -> bool:
    if rel_parts in _EXCLUDED_REL_PATHS:
        return True
    # Never descend into or include any data*/ or data_factory/ directory or the held-out bench.
    if any(part.startswith("data") for part in rel_parts[:-1]):
        return True
    if any(part in {"swarm", "data_factory", "frontier_logs"} for part in rel_parts):
        return True
    return False


def iter_code_files(repo_path: Path) -> list[Path]:
    """Return sorted code files under repo_path, pruning excluded directories."""
    files: list[Path] = []
    for root, dirs, filenames in os.walk(repo_path):
        root_path = Path(root)
        try:
            rel_root = root_path.relative_to(repo_path)
        except ValueError:
            dirs[:] = []
            continue
        rel_parts = rel_root.parts if rel_root != Path(".") else ()
        pruned: list[str] = []
        for d in sorted(dirs):
            if _is_skipped_dir(d):
                continue
            candidate = rel_parts + (d,)
            if any(part.startswith("data") for part in candidate):
                continue
            if d in {"swarm", "frontier_logs"}:
                continue
            pruned.append(d)
        dirs[:] = pruned
        for name in sorted(filenames):
            suffix = Path(name).suffix.lower()
            if suffix not in CODE_SUFFIXES:
                continue
            rel = (rel_root / name).as_posix() if rel_root != Path(".") else name
            rel_parts_file = tuple(rel.split("/"))
            if _is_excluded_rel(rel_parts_file):
                continue
            path = root_path / name
            if not path.is_file():
                continue
            try:
                if path.stat().st_size > 2_000_000:
                    continue
            except OSError:
                continue
            files.append(path)
    files.sort(key=lambda p: p.relative_to(repo_path).as_posix())
    return files


# ---------------------------------------------------------------------------
# Fact containers
# ---------------------------------------------------------------------------

@dataclass
class Symbol:
    name: str
    kind: str
    rel_path: str
    line: int
    signature: str
    doc_summary: str = ""


@dataclass
class Constant:
    name: str
    rel_path: str
    line: int
    value: str


@dataclass
class Endpoint:
    method: str
    path: str
    handler: str
    rel_path: str
    line: int


@dataclass
class Method:
    class_name: str
    name: str
    rel_path: str
    line: int
    signature: str
    doc_summary: str = ""
    is_async: bool = False


@dataclass
class DictSchema:
    rel_path: str
    line: int
    owner: str
    keys: list[str]


@dataclass
class CollectionFact:
    name: str
    rel_path: str
    line: int
    kind: str
    values: list[str]
    display: str


@dataclass
class PatternFact:
    name: str
    rel_path: str
    line: int
    pattern: str
    flags: str = ""


@dataclass
class FormatConstant:
    name: str
    rel_path: str
    line: int
    value: str
    kind: str


@dataclass
class ParamDefault:
    func_name: str
    param_name: str
    default_value: str
    rel_path: str
    line: int


@dataclass
class FileFacts:
    rel_path: str
    language: str
    summary: str = ""
    docstring: str = ""
    classes: list[Symbol] = field(default_factory=list)
    functions: list[Symbol] = field(default_factory=list)
    methods: list[Method] = field(default_factory=list)
    constants: list[Constant] = field(default_factory=list)
    dict_schemas: list[DictSchema] = field(default_factory=list)
    collections: list[CollectionFact] = field(default_factory=list)
    patterns: list[PatternFact] = field(default_factory=list)
    format_constants: list[FormatConstant] = field(default_factory=list)
    param_defaults: list[ParamDefault] = field(default_factory=list)
    endpoints: list[Endpoint] = field(default_factory=list)
    imports: dict[str, list[str]] = field(default_factory=dict)
    cli_flags: list[str] = field(default_factory=list)
    main_guard_desc: str = ""
    ports: list[tuple[int, str]] = field(default_factory=list)
    env_vars: list[tuple[str, str]] = field(default_factory=list)
    has_shebang: bool = False


# ---------------------------------------------------------------------------
# Python AST extraction
# ---------------------------------------------------------------------------

def _node_doc_summary(node: ast.AST, limit: int = 220, max_lines: int = 2) -> str:
    """Return the first 1-2 non-empty docstring lines, whitespace-normalized."""
    doc = ast.get_docstring(node, clean=True) if isinstance(
        node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    ) else None
    if not doc:
        return ""
    collected: list[str] = []
    for raw_line in doc.splitlines():
        cleaned = _clean_ws(raw_line)
        if not cleaned:
            if collected:
                break
            continue
        collected.append(cleaned)
        if len(collected) >= max_lines:
            break
    if not collected:
        return ""
    return _truncate(" ".join(collected), limit)


def _format_scalar(value: Any) -> str | None:
    if isinstance(value, str):
        return _truncate(value.replace("\n", " "), 120)
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return repr(value)
    if value is None:
        return "None"
    return None


def _format_value_node(node: ast.AST) -> str | None:
    """Render a bounded literal / key expression for constant cards."""
    try:
        val = ast.literal_eval(node)
    except Exception:
        val = None
        literal_ok = False
    else:
        literal_ok = True
    if literal_ok:
        scalar = _format_scalar(val)
        if scalar is not None:
            return scalar
        if isinstance(val, (tuple, list)) and len(val) <= 8:
            items = [_format_scalar(v) for v in val]
            if all(x is not None for x in items):
                if isinstance(val, tuple):
                    inner = ", ".join(x for x in items if x is not None)
                    if len(val) == 1:
                        inner += ","
                    return f"({inner})"
                return "[" + ", ".join(x for x in items if x is not None) + "]"
        if isinstance(val, (set, frozenset)) and len(val) <= 8:
            items = sorted(x for x in (_format_scalar(v) for v in val) if x is not None)
            if len(items) == len(val):
                return "{" + ", ".join(items) + "}"
        if isinstance(val, dict) and len(val) <= 4:
            parts = []
            for k, v in val.items():
                ks = _format_scalar(k)
                vs = _format_scalar(v)
                if ks is None or vs is None:
                    parts = []
                    break
                parts.append(f"{ks}: {vs}")
            if parts:
                return "{" + ", ".join(parts) + "}"
        return None

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "compile" and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                return _truncate(f"re.compile({arg.value!r})", 160)
    try:
        rendered = _clean_ws(ast.unparse(node))
    except Exception:
        return None
    if rendered and len(rendered) <= 120:
        return rendered
    return None


def _is_main_guard(test: ast.AST) -> bool:
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    op = test.ops[0]
    if not isinstance(op, (ast.Eq, ast.Is)):
        return False
    left, right = test.left, test.comparators[0]

    def _is_name_main(n: ast.AST) -> bool:
        if isinstance(n, ast.Name) and n.id == "__name__":
            return True
        if isinstance(n, ast.Constant) and n.value == "__name__":
            return True
        return False

    def _is_const_main(n: ast.AST) -> bool:
        return isinstance(n, ast.Constant) and n.value == "__main__"

    return (_is_name_main(left) and _is_const_main(right)) or (
        _is_const_main(left) and _is_name_main(right)
    )


def _summarize_main_block(node: ast.If) -> str:
    parts: list[str] = []
    for stmt in node.body[:4]:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            parts.append(_clean_ws(ast.unparse(stmt)))
            continue
        try:
            rendered = _clean_ws(ast.unparse(stmt))
        except Exception:
            continue
        if rendered:
            parts.append(rendered)
    return _truncate("; ".join(parts), 200)


def _python_import_targets(
    rel_path: str,
    tree: ast.AST,
    module_map: dict[str, str],
) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}

    def _add(target: str | None, names: Iterable[str] = ()) -> None:
        if not target or target == rel_path:
            return
        bucket = found.setdefault(target, set())
        for name in names:
            if name and name != "*":
                bucket.add(name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _add(module_map.get(alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                pkg_parts = list(Path(rel_path).with_suffix("").parts[:-1])
                drop = node.level - 1
                if drop > 0:
                    pkg_parts = pkg_parts[:-drop] if drop < len(pkg_parts) else []
                base_parts = pkg_parts + (node.module.split(".") if node.module else [])
                base_dotted = ".".join(base_parts)
            else:
                base_dotted = node.module or ""
            base_target = module_map.get(base_dotted)
            is_package_base = bool(
                base_target and base_target.endswith("__init__.py")
            ) or node.module is None
            symbol_aliases: list[str] = []
            for alias in node.names:
                name = alias.name
                if name == "*":
                    symbol_aliases.append(name)
                    continue
                sub_dotted = f"{base_dotted}.{name}" if base_dotted else name
                sub_target = module_map.get(sub_dotted)
                if sub_target and (is_package_base or base_target is None):
                    _add(sub_target)
                else:
                    symbol_aliases.append(name)
            if base_target and symbol_aliases:
                _add(base_target, symbol_aliases)
            elif base_target and not symbol_aliases and not node.names:
                _add(base_target)
    return found


_SUFFIX_NAME_RE = re.compile(
    r"(?:^|_)(?:suffix|suffixes|ext|exts|extension|extensions|glob|mime|prefix)(?:_|$)|"
    r"(?:suffix|suffixes|ext|exts|extension|extensions)$",
    re.I,
)
_FORMAT_NAME_RE = re.compile(
    r"(?:^|_)(?:format|fmt|template)(?:_|$)|(?:format|fmt|template)$",
    re.I,
)
_REGEX_NAME_RE = re.compile(
    r"(?:^|_)(?:re|regex|regexp|pattern)(?:_|$)|(?:_re|_regex|_pattern)$",
    re.I,
)


def _render_literal_item(value: Any) -> str:
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return "None"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (tuple, list)):
        return "(" + ", ".join(_render_literal_item(v) for v in value) + ")"
    return _truncate(repr(value), 80)


def _render_collection_display(kind: str, values: list[Any]) -> str:
    if kind in {"set", "frozenset"}:
        items = sorted(_render_literal_item(v) for v in values)
    else:
        items = [_render_literal_item(v) for v in values]
    if kind == "tuple":
        inner = ", ".join(items)
        if len(items) == 1:
            inner += ","
        return f"({inner})"
    if kind == "list":
        return "[" + ", ".join(items) + "]"
    body = "{" + ", ".join(items) + "}"
    if kind == "frozenset":
        return f"frozenset({body})"
    return body


def _is_simple_literal(value: Any) -> bool:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return True
    if isinstance(value, (tuple, list)):
        return all(_is_simple_literal(v) for v in value)
    return False


def _literal_collection(node: ast.AST) -> tuple[str, list[Any]] | None:
    """Recognize literal tuple/list/set/frozenset/tuple()-style module collections."""
    kind = ""
    raw: Any = None
    if isinstance(node, ast.Tuple):
        kind = "tuple"
    elif isinstance(node, ast.List):
        kind = "list"
    elif isinstance(node, ast.Set):
        kind = "set"
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"set", "frozenset", "tuple", "list"}
    ):
        kind = node.func.id
        if not node.args:
            return None
        try:
            raw = ast.literal_eval(node.args[0])
        except Exception:
            return None
        if not isinstance(raw, (tuple, list, set, frozenset)):
            return None
    else:
        return None
    if raw is None:
        try:
            raw = ast.literal_eval(node)
        except Exception:
            return None
    if not isinstance(raw, (tuple, list, set, frozenset)):
        return None
    values = list(raw)
    if not values or len(values) > 64:
        return None
    if not all(_is_simple_literal(v) for v in values):
        return None
    if kind in {"set", "frozenset"}:
        values = sorted(values, key=lambda v: _render_literal_item(v))
    return kind, values


def _qualified_scope(node: ast.AST, parents: dict[ast.AST, ast.AST], include_self: bool = False) -> str:
    names: list[str] = []
    cur: ast.AST | None = node if include_self else parents.get(node)
    while cur is not None:
        if isinstance(cur, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.append(cur.name)
        cur = parents.get(cur)
    return ".".join(reversed(names)) or "module"


def _assignment_target_name(target: ast.AST) -> str:
    if isinstance(target, ast.Name):
        return target.id
    try:
        return _clean_ws(ast.unparse(target))
    except Exception:
        return ""


def _dict_owner(expr: ast.AST, parents: dict[ast.AST, ast.AST]) -> str:
    parent = parents.get(expr)
    scope = _qualified_scope(expr, parents)
    if isinstance(parent, ast.Assign):
        names = [n for n in (_assignment_target_name(t) for t in parent.targets) if n]
        if names:
            return f"assignment `{names[0]}`"
    elif isinstance(parent, ast.AnnAssign) and parent.value is expr:
        name = _assignment_target_name(parent.target)
        if name:
            return f"assignment `{name}`"
    elif isinstance(parent, ast.Return):
        return f"return value of `{scope}`"
    elif isinstance(parent, ast.keyword) and parent.arg:
        return f"`{parent.arg}` argument in `{scope}`"
    elif isinstance(parent, ast.Dict):
        return f"nested dict in `{scope}`"
    if scope != "module":
        return f"inside `{scope}`"
    return "module-level literal"


def _dict_literal_keys(node: ast.Dict) -> list[str]:
    keys: list[str] = []
    for key in node.keys:
        if key is None:
            continue
        if isinstance(key, ast.Constant):
            val = key.value
            if isinstance(val, str):
                text = val
            elif isinstance(val, (int, float, bool)) or val is None:
                text = str(val)
            else:
                continue
        else:
            try:
                text = _clean_ws(ast.unparse(key))
            except Exception:
                continue
        text = _truncate(text, 80)
        if text and text not in keys:
            keys.append(text)
        if len(keys) >= 64:
            break
    return keys


def _extract_python_advanced(
    rel_path: str,
    tree: ast.Module,
    facts: FileFacts,
) -> None:
    """Extract methods, dict schemas, collections, regexes, format constants, defaults."""
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    # Class methods (with signatures and first 1-2 docstring lines).
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        for item in cls.body:
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            try:
                arg_src = _clean_ws(ast.unparse(item.args))
            except Exception:
                arg_src = ""
            prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
            sig = _truncate(f"{prefix} {item.name}({arg_src})", 200)
            facts.methods.append(
                Method(
                    class_name=cls.name,
                    name=item.name,
                    rel_path=rel_path,
                    line=item.lineno,
                    signature=sig,
                    doc_summary=_node_doc_summary(item, 240),
                    is_async=isinstance(item, ast.AsyncFunctionDef),
                )
            )

    # Function parameter default values (module functions, methods, nested).
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        func_name = _qualified_scope(fn, parents, include_self=True)
        positional = list(fn.args.posonlyargs) + list(fn.args.args)
        defaults = list(fn.args.defaults)
        offset = len(positional) - len(defaults)
        pairs: list[tuple[ast.arg, ast.AST]] = []
        for idx, default_node in enumerate(defaults):
            if 0 <= offset + idx < len(positional):
                pairs.append((positional[offset + idx], default_node))
        for arg, default_node in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
            if default_node is not None:
                pairs.append((arg, default_node))
        seen_params: set[str] = set()
        for arg, default_node in pairs:
            if arg.arg in seen_params:
                continue
            seen_params.add(arg.arg)
            try:
                default_text = _truncate(_clean_ws(ast.unparse(default_node)), 180)
            except Exception:
                continue
            if not default_text:
                continue
            facts.param_defaults.append(
                ParamDefault(
                    func_name=func_name,
                    param_name=arg.arg,
                    default_value=default_text,
                    rel_path=rel_path,
                    line=getattr(fn, "lineno", 0),
                )
            )

    # Dict literal schemas (module/function/class level, assignments and returns).
    seen_dicts: set[tuple[int, tuple[str, ...]]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys = _dict_literal_keys(node)
            if not keys:
                continue
            owner = _dict_owner(node, parents)
            key_tuple = tuple(keys)
            marker = (getattr(node, "lineno", 0), key_tuple)
            if marker in seen_dicts:
                continue
            seen_dicts.add(marker)
            facts.dict_schemas.append(
                DictSchema(rel_path, getattr(node, "lineno", 0), owner, keys)
            )
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "dict"
            and node.keywords
        ):
            keys = [kw.arg for kw in node.keywords if kw.arg]
            if not keys:
                continue
            owner = _dict_owner(node, parents)
            marker = (getattr(node, "lineno", 0), tuple(keys))
            if marker in seen_dicts:
                continue
            seen_dicts.add(marker)
            facts.dict_schemas.append(
                DictSchema(rel_path, getattr(node, "lineno", 0), owner, keys)
            )

    # Regex patterns: re.compile calls plus regex-named module string constants.
    seen_patterns: set[tuple[int, str]] = set()
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "compile"
            and node.args
        ):
            continue
        pat_node = node.args[0]
        if isinstance(pat_node, ast.Constant) and isinstance(pat_node.value, (str, bytes)):
            pattern = pat_node.value if isinstance(pat_node.value, str) else pat_node.value.decode("utf-8", "replace")
        else:
            try:
                raw_pat = ast.literal_eval(pat_node)
                pattern = str(raw_pat)
            except Exception:
                try:
                    pattern = _clean_ws(ast.unparse(pat_node))
                except Exception:
                    continue
        if not pattern:
            continue
        parent = parents.get(node)
        name = ""
        if isinstance(parent, (ast.Assign, ast.AnnAssign)):
            if isinstance(parent, ast.Assign):
                targets = parent.targets
            else:
                targets = [parent.target]
            if isinstance(parent, ast.Assign) and parent.value is not node:
                targets = []
            if isinstance(parent, ast.AnnAssign) and parent.value is not node:
                targets = []
            for target in targets:
                if isinstance(target, ast.Name):
                    name = target.id
                    break
        if not name:
            name = _qualified_scope(node, parents)
        flag_parts: list[str] = []
        for extra in list(node.args[1:]):
            try:
                flag_parts.append(_clean_ws(ast.unparse(extra)))
            except Exception:
                pass
        for kw in node.keywords:
            try:
                rendered = _clean_ws(ast.unparse(kw.value))
            except Exception:
                rendered = ""
            if rendered:
                flag_parts.append(f"{kw.arg}={rendered}" if kw.arg else rendered)
        line = getattr(node, "lineno", 0)
        marker = (line, pattern)
        if marker in seen_patterns:
            continue
        seen_patterns.add(marker)
        facts.patterns.append(
            PatternFact(
                name=name,
                rel_path=rel_path,
                line=line,
                pattern=_truncate(pattern, 220),
                flags=_truncate(", ".join(flag_parts), 120),
            )
        )

    # Module-level collections + file-suffix / format / regex string constants.
    collection_by_name: dict[str, CollectionFact] = {}
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value_node = node.value
        if value_node is None:
            continue
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            name = target.id
            if name.startswith("__"):
                continue

            coll = _literal_collection(value_node)
            if coll is not None:
                kind, values = coll
                display = _render_collection_display(kind, values)
                if len(display) <= 1200:
                    fact = CollectionFact(
                        name=name,
                        rel_path=rel_path,
                        line=getattr(node, "lineno", 0),
                        kind=kind,
                        values=[_render_literal_item(v) for v in values],
                        display=display,
                    )
                    facts.collections.append(fact)
                    collection_by_name[name] = fact

            # Regex-named plain string constants (not compiled calls).
            if (
                isinstance(value_node, ast.Constant)
                and isinstance(value_node.value, str)
                and _REGEX_NAME_RE.search(name)
            ):
                pat = value_node.value
                if pat and (getattr(node, "lineno", 0), pat) not in seen_patterns:
                    seen_patterns.add((getattr(node, "lineno", 0), pat))
                    facts.patterns.append(
                        PatternFact(
                            name=name,
                            rel_path=rel_path,
                            line=getattr(node, "lineno", 0),
                            pattern=_truncate(pat, 220),
                        )
                    )

            # Format / file-extension / suffix constants.
            fmt_kind = ""
            fmt_value = ""
            coll_fact = collection_by_name.get(name)
            if coll_fact is not None and _SUFFIX_NAME_RE.search(name):
                fmt_kind = "file-suffix collection"
                fmt_value = coll_fact.display
            elif isinstance(value_node, ast.Constant) and isinstance(value_node.value, str):
                raw_str = value_node.value
                if _SUFFIX_NAME_RE.search(name) or (
                    raw_str.startswith(".") and 1 < len(raw_str) <= 12 and " " not in raw_str
                ):
                    fmt_kind = "file-suffix"
                    fmt_value = raw_str
                elif _FORMAT_NAME_RE.search(name) or (
                    ("{" in raw_str and "}" in raw_str) or "%s" in raw_str
                ):
                    fmt_kind = "format"
                    fmt_value = raw_str
            if fmt_kind and fmt_value:
                facts.format_constants.append(
                    FormatConstant(
                        name=name,
                        rel_path=rel_path,
                        line=getattr(node, "lineno", 0),
                        value=_truncate(fmt_value, 240),
                        kind=fmt_kind,
                    )
                )


def _extract_python(
    rel_path: str,
    source: str,
    module_map: dict[str, str],
) -> FileFacts | None:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return FileFacts(
            rel_path=rel_path,
            language="python",
            summary="Python source file (AST parse failed).",
        )

    facts = FileFacts(rel_path=rel_path, language="python")
    facts.has_shebang = source.startswith("#!")

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            bases = [_clean_ws(ast.unparse(b)) for b in node.bases]
            sig = f"class {node.name}" + (f"({', '.join(bases)})" if bases else "")
            methods = [
                n.name
                for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not n.name.startswith("_")
            ]
            detail = _node_doc_summary(node, 180)
            if not detail:
                detail = (
                    "public methods: " + ", ".join(methods[:8])
                    if methods
                    else f"defined at line {node.lineno}"
                )
            facts.classes.append(
                Symbol(
                    name=node.name,
                    kind="class",
                    rel_path=rel_path,
                    line=node.lineno,
                    signature=sig,
                    doc_summary=detail,
                )
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            try:
                arg_src = _clean_ws(ast.unparse(node.args))
            except Exception:
                arg_src = ""
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            sig = f"{prefix} {node.name}({arg_src})"
            detail = _node_doc_summary(node, 180) or f"defined at line {node.lineno}"
            facts.functions.append(
                Symbol(
                    name=node.name,
                    kind="function",
                    rel_path=rel_path,
                    line=node.lineno,
                    signature=_truncate(sig, 180),
                    doc_summary=detail,
                )
            )
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value_node = node.value
            if value_node is None:
                continue
            for target in targets:
                if isinstance(target, ast.Name) and _CONST_NAME_RE.match(target.id):
                    rendered = _format_value_node(value_node)
                    if rendered is not None:
                        facts.constants.append(
                            Constant(
                                name=target.id,
                                rel_path=rel_path,
                                line=node.lineno,
                                value=rendered,
                            )
                        )

    # Endpoints from route decorators.
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call) or not isinstance(dec.func, ast.Attribute):
                    continue
                attr = dec.func.attr
                path_val = None
                if dec.args and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str):
                    path_val = dec.args[0].value
                if attr in _HTTP_METHODS and path_val:
                    method = "WEBSOCKET" if attr == "websocket" else attr.upper()
                    facts.endpoints.append(
                        Endpoint(method, path_val, node.name, rel_path, getattr(dec, "lineno", node.lineno))
                    )
                elif attr in {"api_route", "route"} and path_val:
                    methods: list[str] = []
                    for kw in dec.keywords:
                        if kw.arg == "methods":
                            if isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                                for elt in kw.value.elts:
                                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                        methods.append(elt.value.upper())
                            elif isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                                methods.append(kw.value.value.upper())
                    for m in methods or ["GET"]:
                        facts.endpoints.append(
                            Endpoint(m, path_val, node.name, rel_path, getattr(dec, "lineno", node.lineno))
                        )

    # Main guard + CLI flags.
    for node in tree.body:
        if isinstance(node, ast.If) and _is_main_guard(node.test):
            facts.main_guard_desc = _summarize_main_block(node)
            break
    flag_set: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "add_argument":
                for arg in node.args:
                    if (
                        isinstance(arg, ast.Constant)
                        and isinstance(arg.value, str)
                        and arg.value.startswith("-")
                        and len(arg.value) > 1
                    ):
                        flag_set.add(arg.value)
    facts.cli_flags = sorted(flag_set)

    # Environment variables + AST port facts.
    env_order: dict[str, str] = {}
    port_facts: dict[int, str] = {}

    def _add_env(var: str, default: str) -> None:
        if not var:
            return
        if var not in env_order or (not env_order[var] and default):
            env_order[var] = default

    def _add_port(port: int, clue: str) -> None:
        if 1024 <= port <= 65535 and port not in port_facts:
            port_facts[port] = clue

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            call_name = ""
            try:
                call_name = _clean_ws(ast.unparse(node.func))
            except Exception:
                call_name = ""
            # env reads
            if call_name in {"os.getenv", "os.environ.get", "getenv", "environ.get"} and node.args:
                var = None
                if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    var = node.args[0].value
                default = ""
                if len(node.args) > 1:
                    try:
                        dval = ast.literal_eval(node.args[1])
                    except Exception:
                        dval = _format_value_node(node.args[1])
                    if dval is not None:
                        default = _truncate(str(dval), 80) if not isinstance(dval, str) else _truncate(dval, 80)
                if var:
                    _add_env(var, default)
                    if "PORT" in var.upper() and default.isdigit():
                        _add_port(int(default), f"default of environment variable `{var}`")
            # port= keyword
            for kw in node.keywords:
                if kw.arg == "port" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                    _add_port(kw.value.value, f"`port=` argument to `{call_name}`")
                if kw.arg == "default" and call_name.endswith("add_argument"):
                    option_hint = ""
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        option_hint = node.args[0].value
                    if "port" in option_hint.lower() and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                        _add_port(kw.value.value, f"default of CLI option `{option_hint}`")
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            try:
                base = _clean_ws(ast.unparse(node.value))
            except Exception:
                base = ""
            if base in {"os.environ", "environ"}:
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    _add_env(node.slice.value, "")

    # Constants named *PORT* also count as port facts.
    for const in facts.constants:
        if "PORT" in const.name.upper() and const.value.isdigit():
            _add_port(int(const.value), f"constant `{const.name}`")

    facts.env_vars = list(env_order.items())
    facts.ports = sorted(port_facts.items())

    # Methods, dict schemas, collections, regex patterns, format constants, defaults.
    _extract_python_advanced(rel_path, tree, facts)

    # Imports (local repository modules only).
    raw_imports = _python_import_targets(rel_path, tree, module_map)
    facts.imports = {target: sorted(names) for target, names in sorted(raw_imports.items())}

    doc_summary = _node_doc_summary(tree, 240)
    facts.docstring = doc_summary
    if not doc_summary:
        parts: list[str] = []
        if facts.endpoints:
            preview = ", ".join(f"{e.method} {e.path}" for e in facts.endpoints[:5])
            extra = f" (+{len(facts.endpoints) - 5} more)" if len(facts.endpoints) > 5 else ""
            parts.append(f"HTTP API module exposing {len(facts.endpoints)} route(s): {preview}{extra}")
        if facts.classes:
            parts.append("public classes: " + ", ".join(c.name for c in facts.classes[:6]))
        if facts.functions:
            parts.append("public functions: " + ", ".join(f.name for f in facts.functions[:6]))
        if not parts and facts.constants:
            parts.append("top-level constants: " + ", ".join(c.name for c in facts.constants[:6]))
        if not parts:
            parts.append("internal Python helper module with no public classes or functions")
        doc_summary = _truncate("; ".join(parts), 240)
    facts.summary = doc_summary
    return facts


# ---------------------------------------------------------------------------
# JavaScript / TypeScript text analysis
# ---------------------------------------------------------------------------

_JS_FUNC_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)",
    re.MULTILINE,
)
_JS_CLASS_RE = re.compile(r"^\s*(?:export\s+)?(?:default\s+)?class\s+([A-Za-z_$][\w$]*)", re.MULTILINE)
_JS_TYPE_RE = re.compile(r"^\s*(?:export\s+)?(?:interface|type)\s+([A-Za-z_$][\w$]*)", re.MULTILINE)
_JS_EXPORT_VAR_RE = re.compile(r"^\s*export\s+(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*[:=]", re.MULTILINE)
_JS_CONST_RE = re.compile(r"^\s*(?:export\s+)?const\s+([A-Z][A-Z0-9_]{2,})\s*[:=]\s*(.+?);?\s*$", re.MULTILINE)
_JS_FROM_RE = re.compile(r"""(?:from\s+|import\s*\(\s*|require\s*\(\s*)['"]([^'"]+)['"]""")
_JS_ENV_RE = re.compile(r"""process\.env(?:\.([A-Za-z_][\w]*)|\[\s*['"]([^'"]+)['"]\s*\])""")
_JS_ROUTE_RE = re.compile(
    r"""\b(?:app|router|server)\.(get|post|put|delete|patch)\s*\(\s*['"`]([^'"`]+)['"`](?:\s*,\s*([A-Za-z_$][\w$]*))?""",
    re.MULTILINE,
)
_FLAG_RE = re.compile(r"(?<![\w-])--[A-Za-z][\w-]*")


def _leading_comment_summary(source: str, limit: int = 220) -> str:
    lines = source.splitlines()
    collected: list[str] = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if idx == 0 and stripped.startswith("#!"):
            continue
        if not stripped:
            if collected:
                break
            continue
        if stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*"):
            cleaned = re.sub(r"^(/\*+|//+|\*+)\s?", "", stripped)
            cleaned = re.sub(r"\*/\s*$", "", cleaned).strip()
            if cleaned:
                collected.append(cleaned)
            continue
        break
    return _truncate(" ".join(collected), limit) if collected else ""


def _resolve_relative_import(
    importer_rel: str,
    spec: str,
    js_files: set[str],
) -> str | None:
    if not spec.startswith("."):
        return None
    base = posixpath.normpath(posixpath.join(posixpath.dirname(importer_rel), spec))
    candidates = [
        base,
        base + ".ts",
        base + ".tsx",
        base + ".js",
        base + ".jsx",
        base + ".mjs",
        base + ".cjs",
        posixpath.join(base, "index.ts"),
        posixpath.join(base, "index.tsx"),
        posixpath.join(base, "index.js"),
    ]
    for candidate in candidates:
        if candidate in js_files:
            return candidate
    return None


def _extract_js(rel_path: str, source: str, js_files: set[str]) -> FileFacts:
    language = "typescript" if rel_path.endswith((".ts", ".tsx")) else "javascript"
    facts = FileFacts(rel_path=rel_path, language=language)
    facts.has_shebang = source.startswith("#!")

    seen_symbols: set[tuple[str, str]] = set()

    for m in _JS_CLASS_RE.finditer(source):
        name = m.group(1)
        if name.startswith("_"):
            continue
        line_no = source[: m.start()].count("\n") + 1
        sig = _truncate(m.group(0), 160)
        if ("class", name) not in seen_symbols:
            seen_symbols.add(("class", name))
            facts.classes.append(
                Symbol(name, "class", rel_path, line_no, sig, f"declared at line {line_no}")
            )

    for m in _JS_TYPE_RE.finditer(source):
        name = m.group(1)
        if name.startswith("_"):
            continue
        line_no = source[: m.start()].count("\n") + 1
        sig = _truncate(m.group(0), 160)
        if ("type", name) not in seen_symbols:
            seen_symbols.add(("type", name))
            facts.classes.append(
                Symbol(name, "type", rel_path, line_no, sig, f"declared at line {line_no}")
            )

    for m in _JS_FUNC_RE.finditer(source):
        name = m.group(1)
        if name.startswith("_"):
            continue
        line_no = source[: m.start()].count("\n") + 1
        args = _clean_ws(m.group(2))
        sig = _truncate(f"function {name}({args})", 160)
        if ("function", name) not in seen_symbols:
            seen_symbols.add(("function", name))
            facts.functions.append(
                Symbol(name, "function", rel_path, line_no, sig, f"declared at line {line_no}")
            )

    # Exported constants (including non-uppercase exported const declarations).
    for m in _JS_CONST_RE.finditer(source):
        name = m.group(1)
        if name.startswith("_"):
            continue
        value = _truncate(_clean_ws(m.group(2)), 110)
        if not value:
            continue
        line_no = source[: m.start()].count("\n") + 1
        facts.constants.append(Constant(name, rel_path, line_no, value))

    # Local imports only.
    imports: dict[str, set[str]] = {}
    for m in _JS_FROM_RE.finditer(source):
        spec = m.group(1)
        target = _resolve_relative_import(rel_path, spec, js_files)
        if target and target != rel_path:
            imports.setdefault(target, set())
    facts.imports = {k: sorted(v) for k, v in sorted(imports.items())}

    # Endpoints.
    for m in _JS_ROUTE_RE.finditer(source):
        method = m.group(1).upper()
        path = m.group(2)
        handler = m.group(3) or "inline_handler"
        line_no = source[: m.start()].count("\n") + 1
        facts.endpoints.append(Endpoint(method, path, handler, rel_path, line_no))

    # env vars
    env_order: dict[str, str] = {}
    for m in _JS_ENV_RE.finditer(source):
        var = m.group(1) or m.group(2)
        if var and var not in env_order:
            env_order[var] = ""
    facts.env_vars = list(env_order.items())

    # CLI flags from strings / argv usage.
    flags = sorted({f for f in _FLAG_RE.findall(source) if len(f) > 2})
    facts.cli_flags = flags

    leading = _leading_comment_summary(source)
    if not leading:
        parts: list[str] = []
        if facts.classes:
            parts.append("public classes/types: " + ", ".join(c.name for c in facts.classes[:6]))
        if facts.functions:
            parts.append("public functions: " + ", ".join(f.name for f in facts.functions[:6]))
        if facts.endpoints:
            parts.append(
                "HTTP routes: "
                + ", ".join(f"{e.method} {e.path}" for e in facts.endpoints[:5])
            )
        if not parts:
            parts.append("module with no exported public functions or classes")
        leading = _truncate(f"{language.capitalize()} module; " + "; ".join(parts), 240)
    facts.summary = leading
    return facts


# ---------------------------------------------------------------------------
# Shell text analysis
# ---------------------------------------------------------------------------

_SHELL_FUNC_RE = re.compile(r"^\s*(?:function\s+)?([A-Za-z_][\w]*)\s*\(\s*\)\s*\{", re.MULTILINE)
_SHELL_SOURCE_RE = re.compile(r"^\s*(?:source|\.)\s+([^\s;]+)", re.MULTILINE)
_SHELL_EXPORT_RE = re.compile(r"\bexport\s+([A-Za-z_][A-Za-z0-9_]*)=")
_SHELL_ENV_ASSIGN_RE = re.compile(r"\b((?:LIVING_MIND_[A-Z0-9_]+|[A-Z][A-Z0-9_]*_PORT))\s*=")


def _is_port_context_line(line: str) -> bool:
    lower = line.lower()
    if re.search(r"\bport\b", lower) or "PORT" in line:
        return True
    if re.search(r"(?:localhost|127\.0\.0\.1|0\.0\.0\.0):\s*['\"]?\d", line):
        return True
    return False


def _extract_raw_ports(source: str) -> list[tuple[int, str]]:
    candidates: list[tuple[int, int, int, str]] = []
    for idx, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "//", "/*", "*")):
            continue
        if not _is_port_context_line(line):
            continue
        numbers = [
            int(n)
            for n in re.findall(r"(?<![\w.])(\d{2,5})(?![\w.])", line)
            if 1024 <= int(n) <= 65535
        ]
        if not numbers:
            continue
        priority = 0 if re.search(r"(?:PORT=|--port|port\s*[:=]|LIVING_MIND_[A-Z_]*PORT\s*=)", line) else 1
        masked = _clean_ws(line)
        masked = re.sub(r"\b\d{2,5}\b", "<PORT>", masked)
        clue = f"line {idx} (`{_truncate(masked, 100)}`)"
        for number in numbers:
            candidates.append((priority, idx, number, clue))
    candidates.sort(key=lambda item: (item[0], item[1]))
    chosen: dict[int, str] = {}
    for _priority, _idx, number, clue in candidates:
        if number not in chosen:
            chosen[number] = clue
    return sorted(chosen.items())


def _shell_cli_flags(source: str) -> list[str]:
    """Prefer flags parsed in shell ``case`` branches; fall back to text scan."""
    case_flags: set[str] = set()
    for line in source.splitlines():
        stripped = line.strip()
        if ")" not in stripped:
            continue
        pattern = stripped.split(")", 1)[0].strip()
        if not pattern or len(pattern) > 120:
            continue
        # Only inspect case-branch patterns made of flags/alternation characters.
        if not re.fullmatch(r"[\sA-Za-z0-9_|=\-*\"']+", pattern):
            continue
        found = re.findall(r"(?<![\w-])--[A-Za-z][\w-]*", pattern)
        case_flags.update(found)
    if case_flags:
        return sorted(f for f in case_flags if len(f) > 2)
    return sorted({f for f in _FLAG_RE.findall(source) if len(f) > 2})


def _extract_shell(rel_path: str, source: str, code_files: set[str]) -> FileFacts:
    facts = FileFacts(rel_path=rel_path, language="shell")
    facts.has_shebang = source.startswith("#!")

    seen: set[str] = set()
    for m in _SHELL_FUNC_RE.finditer(source):
        name = m.group(1)
        if name.startswith("_"):
            continue
        line_no = source[: m.start()].count("\n") + 1
        if name in seen:
            continue
        seen.add(name)
        facts.functions.append(
            Symbol(
                name,
                "shell function",
                rel_path,
                line_no,
                _truncate(f"{name}()", 160),
                f"shell function declared at line {line_no}",
            )
        )

    imports: dict[str, set[str]] = {}
    for m in _SHELL_SOURCE_RE.finditer(source):
        raw_path = m.group(1).strip().strip("\"'")
        if raw_path.startswith("$") or raw_path.startswith("/"):
            continue
        candidate = posixpath.normpath(posixpath.join(posixpath.dirname(rel_path), raw_path))
        if candidate in code_files and candidate != rel_path:
            imports.setdefault(candidate, set())
    facts.imports = {k: sorted(v) for k, v in sorted(imports.items())}

    env_order: dict[str, str] = {}
    for m in _SHELL_ENV_ASSIGN_RE.finditer(source):
        name = m.group(1)
        if name not in env_order:
            env_order[name] = ""
    for m in _SHELL_EXPORT_RE.finditer(source):
        name = m.group(1)
        if name not in env_order:
            env_order[name] = ""
    facts.env_vars = list(env_order.items())

    flags = _shell_cli_flags(source)
    facts.cli_flags = flags

    facts.ports = _extract_raw_ports(source)

    leading = _leading_comment_summary(source, 240)
    if not leading:
        parts: list[str] = []
        if facts.functions:
            parts.append("shell functions: " + ", ".join(f.name for f in facts.functions[:6]))
        if flags:
            parts.append("CLI flags: " + ", ".join(flags[:6]))
        if not parts:
            parts.append("shell script with internal helpers")
        leading = _truncate("Shell script; " + "; ".join(parts), 240)
    facts.summary = leading
    if facts.has_shebang:
        first_line = source.splitlines()[0] if source.splitlines() else "#!/bin/sh"
        facts.main_guard_desc = f"executable shell script with shebang `{_truncate(first_line, 80)}`"
    return facts


# ---------------------------------------------------------------------------
# Repository extraction + anti-leak filter
# ---------------------------------------------------------------------------

def extract_repository(repo_path: Path) -> list[FileFacts]:
    repo_path = repo_path.resolve()
    code_paths = iter_code_files(repo_path)
    rel_paths = [p.relative_to(repo_path).as_posix() for p in code_paths]
    rel_set = set(rel_paths)

    # Module dotted map for Python absolute imports.
    module_map: dict[str, str] = {}
    for rel in rel_paths:
        if not rel.endswith(".py"):
            continue
        parts = Path(rel).with_suffix("").parts
        if parts and parts[-1] == "__init__":
            dotted = ".".join(parts[:-1])
            if dotted:
                module_map[dotted] = rel
        else:
            module_map[".".join(parts)] = rel

    js_files = {rel for rel in rel_paths if Path(rel).suffix.lower() in JS_SUFFIXES}

    facts_list: list[FileFacts] = []
    for path, rel in zip(code_paths, rel_paths):
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        suffix = path.suffix.lower()
        if suffix in PYTHON_SUFFIXES:
            facts = _extract_python(rel, source, module_map)
        elif suffix in JS_SUFFIXES:
            facts = _extract_js(rel, source, js_files)
        elif suffix in SHELL_SUFFIXES:
            facts = _extract_shell(rel, source, rel_set)
        else:
            continue
        if facts is None:
            continue
        if not facts.ports and suffix in SHELL_SUFFIXES | JS_SUFFIXES:
            facts.ports = _extract_raw_ports(source)
        facts_list.append(facts)
    return facts_list


def _benchmark_path(repo_path: Path) -> Path:
    return repo_path.joinpath(*_BENCHMARK_PARTS)


def load_benchmark_questions(bench_path: Path) -> list[str]:
    """Safely read the held-out question strings from a benchmark file via AST.

    Never imports or executes the benchmark module.
    """
    if not bench_path.exists():
        return []
    try:
        source = bench_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source)
    except Exception:
        return []
    for node in tree.body:
        target_names: list[str] = []
        value_node: ast.AST | None = None
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    target_names.append(target.id)
            value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_names.append(node.target.id)
            value_node = node.value
        if "BENCHMARK" in target_names and value_node is not None:
            try:
                raw = ast.literal_eval(value_node)
            except Exception:
                return []
            questions: list[str] = []
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict) and isinstance(item.get("question"), str):
                        questions.append(item["question"])
            return questions
    return []


class AntiLeakFilter:
    """Rejects cards overlapping held-out questions by >=10-gram or normalized prompt."""

    def __init__(self, questions: Iterable[str], ngram_size: int = _NGRAM_SIZE):
        self.questions = [str(q) for q in questions if str(q).strip()]
        self.ngram_size = ngram_size
        self.question_ngrams: set[tuple[str, ...]] = set()
        self.normalized_questions: list[str] = []
        for q in self.questions:
            self.question_ngrams |= _ngrams(q, ngram_size)
            nq = normalize_text(q)
            if nq:
                self.normalized_questions.append(nq)

    def leak_reason(self, prompt: str, completion: str) -> str | None:
        norm_prompt = normalize_text(prompt)
        if norm_prompt:
            for nq in self.normalized_questions:
                if norm_prompt == nq or nq in norm_prompt:
                    return "normalized_prompt_match"
        combined = f"{prompt} {completion}"
        if self.question_ngrams:
            overlap = _ngrams(combined, self.ngram_size) & self.question_ngrams
            if overlap:
                return "ngram_overlap"
        return None

    def filter_cards(self, cards: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
        kept: list[dict[str, str]] = []
        filtered = 0
        for card in cards:
            if self.leak_reason(card["prompt"], card["completion"]):
                filtered += 1
                continue
            kept.append(card)
        return kept, filtered


# ---------------------------------------------------------------------------
# Card generation
# ---------------------------------------------------------------------------

class _Deck:
    def __init__(self) -> None:
        self.cards: list[dict[str, str]] = []
        self._by_prompt: dict[str, dict[str, str]] = {}
        self.conflicts = 0

    def add(self, prompt: str, completion: str, category: str, source_file: str) -> bool:
        prompt = _clean_ws(prompt)
        completion = _clean_ws(completion)
        source_file = str(source_file)
        if not prompt or not completion or not source_file:
            return False
        key = normalize_text(prompt)
        if not key:
            return False
        existing = self._by_prompt.get(key)
        if existing is not None:
            if existing["completion"] != completion:
                self.conflicts += 1
            return False
        card = {
            "prompt": prompt,
            "completion": completion,
            "category": category,
            "source_file": source_file,
        }
        self._by_prompt[key] = card
        self.cards.append(card)
        return True


def _generate_cards(facts_list: list[FileFacts]) -> list[dict[str, str]]:
    deck = _Deck()

    # Global symbol/name/endpoint statistics for disambiguation.
    symbol_name_counts: Counter[tuple[str, str]] = Counter()
    for facts in facts_list:
        for sym in facts.classes + facts.functions:
            symbol_name_counts[(sym.kind, sym.name)] += 1

    endpoint_file_counts: Counter[tuple[str, str]] = Counter()
    for facts in facts_list:
        for ep in facts.endpoints:
            endpoint_file_counts[(ep.method, ep.path)] += 1

    imports_by_target: dict[str, set[str]] = defaultdict(set)
    for facts in facts_list:
        for target in facts.imports:
            imports_by_target[target].add(facts.rel_path)

    flag_files: dict[str, list[str]] = defaultdict(list)
    for facts in facts_list:
        for flag in facts.cli_flags:
            flag_files[flag].append(facts.rel_path)

    env_files: dict[tuple[str, str], list[str]] = defaultdict(list)
    for facts in facts_list:
        for var, default in facts.env_vars:
            env_files[(var, default)].append(facts.rel_path)

    # Edge symbol import uniqueness for reverse cards.
    edge_profiles: Counter[tuple[str, tuple[str, ...]]] = Counter()
    for facts in facts_list:
        for target, symbols in facts.imports.items():
            edge_profiles[(target, tuple(symbols))] += 1

    main_desc_counts: Counter[str] = Counter(
        f.main_guard_desc for f in facts_list if f.main_guard_desc
    )
    port_clue_counts: Counter[tuple[int, str]] = Counter()
    for facts in facts_list:
        for port, clue in facts.ports:
            port_clue_counts[(port, clue)] += 1

    module_doc_counts: Counter[str] = Counter(
        f.docstring for f in facts_list if f.docstring
    )
    collection_item_path_counts: Counter[tuple[str, str]] = Counter()
    global_collection_names: dict[str, set[str]] = defaultdict(set)
    format_value_path_counts: Counter[tuple[str, str]] = Counter()
    regex_pattern_path_counts: Counter[tuple[str, str]] = Counter()
    regex_pattern_files: dict[str, set[str]] = defaultdict(set)
    for facts in facts_list:
        for coll in facts.collections:
            global_collection_names[coll.name].add(facts.rel_path)
            for item in set(coll.values):
                collection_item_path_counts[(facts.rel_path, item)] += 1
        for fmt in facts.format_constants:
            format_value_path_counts[(facts.rel_path, fmt.value)] += 1
        for pat in facts.patterns:
            regex_pattern_path_counts[(facts.rel_path, pat.pattern)] += 1
            regex_pattern_files[pat.pattern].add(facts.rel_path)
    # Per-file duplicate file-suffix names (e.g. constants reassigned) are disambiguated by line.
    default_path_counts: Counter[tuple[str, str]] = Counter()
    for facts in facts_list:
        for pd in facts.param_defaults:
            default_path_counts[(facts.rel_path, pd.default_value)] += 1

    for facts in facts_list:
        rel_path = facts.rel_path
        summary = facts.summary or f"Source file {rel_path}."

        # Module / file ownership & responsibility (forward + reverse).
        deck.add(
            f"What is the documented responsibility or role of `{rel_path}`?",
            summary,
            "module_responsibility",
            rel_path,
        )
        deck.add(
            f'Which repository file has this responsibility: "{_safe_quote(summary)}"?',
            rel_path,
            "module_responsibility",
            rel_path,
        )
        if facts.docstring:
            deck.add(
                f"What is the module docstring of `{rel_path}` (first 1-2 lines)?",
                facts.docstring,
                "module_docstring",
                rel_path,
            )
            if module_doc_counts[facts.docstring] == 1:
                deck.add(
                    f'Which repository file has this module docstring: "{_safe_quote(facts.docstring)}"?',
                    rel_path,
                    "module_docstring",
                    rel_path,
                )

        # Public classes / functions / types (bidirectional).
        for sym in facts.classes + facts.functions:
            kind = sym.kind
            cat = {
                "class": "public_class",
                "function": "public_function",
                "type": "public_type",
                "shell function": "shell_function",
            }.get(kind, "public_symbol")
            disambig = ""
            if symbol_name_counts[(kind, sym.name)] > 1:
                disambig = f" with signature `{_safe_quote(sym.signature)}`"
            deck.add(
                f"Which repository file defines the public {kind} `{sym.name}`{disambig}?",
                rel_path,
                cat,
                rel_path,
            )
            deck.add(
                f"What is the declared signature of the public {kind} `{sym.name}` in `{rel_path}`?",
                sym.signature,
                cat,
                rel_path,
            )
            deck.add(
                f"Which public {kind} in `{rel_path}` has the signature `{_safe_quote(sym.signature)}`?",
                sym.name,
                cat,
                rel_path,
            )
            if sym.kind not in {"shell function", "type"} and sym.doc_summary:
                deck.add(
                    f"What does the public {kind} `{sym.name}` in `{rel_path}` do?",
                    sym.doc_summary,
                    cat,
                    rel_path,
                )
                deck.add(
                    f'Which public {kind} in `{rel_path}` has this documented role: "{_safe_quote(sym.doc_summary)}"?',
                    sym.name,
                    cat,
                    rel_path,
                )

        # Top-level constants.
        for const in facts.constants:
            deck.add(
                f"What is the value or expression of the top-level constant `{const.name}` in `{rel_path}`?",
                const.value,
                "constant",
                rel_path,
            )
            deck.add(
                f"Which module defines the top-level constant `{const.name}` with value `{_safe_quote(const.value)}`?",
                rel_path,
                "constant",
                rel_path,
            )

        # Class methods (signatures, ownership, docstrings; bidirectional).
        for method in facts.methods:
            qual = f"{method.class_name}.{method.name}"
            deck.add(
                f"Which repository file defines the method `{qual}`?",
                rel_path,
                "class_method",
                rel_path,
            )
            deck.add(
                f"What is the declared signature of the method `{method.name}` of class `{method.class_name}` in `{rel_path}`?",
                method.signature,
                "class_method",
                rel_path,
            )
            deck.add(
                f"Which method of class `{method.class_name}` in `{rel_path}` has the signature `{_safe_quote(method.signature)}`?",
                method.name,
                "class_method",
                rel_path,
            )
            if method.doc_summary:
                deck.add(
                    f"What does the method `{method.name}` of class `{method.class_name}` in `{rel_path}` do?",
                    method.doc_summary,
                    "class_method",
                    rel_path,
                )
                deck.add(
                    f'Which method of class `{method.class_name}` in `{rel_path}` has this documented role: "{_safe_quote(method.doc_summary)}"?',
                    method.name,
                    "class_method",
                    rel_path,
                )

        # Dict literal schemas / config dict keys (bidirectional).
        for schema in facts.dict_schemas:
            keys_txt = ", ".join(schema.keys)
            deck.add(
                f"Which dictionary keys are defined in the dict literal at line {schema.line} in `{rel_path}` ({schema.owner})?",
                keys_txt,
                "dict_schema",
                rel_path,
            )
            deck.add(
                f"Which dict schema or owner in `{rel_path}` defines the keys `{keys_txt}` at line {schema.line}?",
                schema.owner,
                "dict_schema",
                rel_path,
            )

        # Module-level tuples/sets/lists of constants/strings.
        for coll in facts.collections:
            if len(global_collection_names[coll.name]) == 1:
                deck.add(
                    f"Which repository file defines the module-level {coll.kind} `{coll.name}`?",
                    rel_path,
                    "module_collection",
                    rel_path,
                )
            deck.add(
                f"What values are defined in the module-level {coll.kind} `{coll.name}` in `{rel_path}`?",
                coll.display,
                "module_collection",
                rel_path,
            )
            if len(coll.display) <= 300:
                deck.add(
                    f"Which module-level {coll.kind} in `{rel_path}` has these values: `{_safe_quote(coll.display)}`?",
                    coll.name,
                    "module_collection",
                    rel_path,
                )
            for item in coll.values:
                if collection_item_path_counts[(rel_path, item)] == 1:
                    deck.add(
                        f"Which module-level {coll.kind} in `{rel_path}` contains the item `{_safe_quote(item)}`?",
                        coll.name,
                        "module_collection",
                        rel_path,
                    )

        # File-extension/suffix/format constants.
        for fmt in facts.format_constants:
            if fmt.kind == "file-suffix collection":
                deck.add(
                    f"Which file extensions or suffixes are defined by `{fmt.name}` in `{rel_path}`?",
                    fmt.value,
                    "file_extension",
                    rel_path,
                )
            elif fmt.kind == "file-suffix":
                deck.add(
                    f"What file extension or suffix does `{fmt.name}` define in `{rel_path}`?",
                    fmt.value,
                    "file_extension",
                    rel_path,
                )
            else:
                deck.add(
                    f"What format string or template does `{fmt.name}` define in `{rel_path}`?",
                    fmt.value,
                    "format_constant",
                    rel_path,
                )
            deck.add(
                f"Which repository file defines the {fmt.kind} constant `{fmt.name}`?",
                rel_path,
                "format_constant" if fmt.kind == "format" else "file_extension",
                rel_path,
            )
            if format_value_path_counts[(rel_path, fmt.value)] == 1:
                deck.add(
                    f"Which constant in `{rel_path}` defines the {fmt.kind} value `{_safe_quote(fmt.value)}`?",
                    fmt.name,
                    "format_constant" if fmt.kind == "format" else "file_extension",
                    rel_path,
                )

        # Regex patterns (compiled or string constants).
        for pat in facts.patterns:
            if len(regex_pattern_files[pat.pattern]) == 1:
                deck.add(
                    f"Which repository file defines the regex pattern `{_safe_quote(pat.pattern)}`?",
                    rel_path,
                    "regex_pattern",
                    rel_path,
                )
            deck.add(
                f"What regex pattern is compiled or defined as `{pat.name}` in `{rel_path}`?",
                pat.pattern,
                "regex_pattern",
                rel_path,
            )
            if regex_pattern_path_counts[(rel_path, pat.pattern)] == 1:
                deck.add(
                    f"Which regex constant or assignment in `{rel_path}` holds the pattern `{_safe_quote(pat.pattern)}`?",
                    pat.name,
                    "regex_pattern",
                    rel_path,
                )
            else:
                deck.add(
                    f"Which regex constant or assignment in `{rel_path}` holds the pattern `{_safe_quote(pat.pattern)}` at line {pat.line}?",
                    pat.name,
                    "regex_pattern",
                    rel_path,
                )
            if pat.flags:
                deck.add(
                    f"What regex flags are applied to `{pat.name}` in `{rel_path}`?",
                    pat.flags,
                    "regex_pattern",
                    rel_path,
                )

        # Function parameter default values.
        defaults_by_func: dict[str, list[ParamDefault]] = defaultdict(list)
        for pd in facts.param_defaults:
            defaults_by_func[pd.func_name].append(pd)
        for func_name, pds in defaults_by_func.items():
            joined = ", ".join(f"{pd.param_name}={pd.default_value}" for pd in pds)
            deck.add(
                f"What parameter defaults does the function `{func_name}` in `{rel_path}` declare?",
                joined,
                "parameter_default",
                rel_path,
            )
            for pd in pds:
                deck.add(
                    f"What is the default value of parameter `{pd.param_name}` in function `{pd.func_name}` in `{rel_path}`?",
                    pd.default_value,
                    "parameter_default",
                    rel_path,
                )
                deck.add(
                    f"Which parameter of function `{pd.func_name}` in `{rel_path}` has the default value `{_safe_quote(pd.default_value)}`?",
                    pd.param_name,
                    "parameter_default",
                    rel_path,
                )
                if default_path_counts[(rel_path, pd.default_value)] == 1:
                    deck.add(
                        f"Which function parameter in `{rel_path}` has the default value `{_safe_quote(pd.default_value)}`?",
                        f"{pd.func_name}({pd.param_name})",
                        "parameter_default",
                        rel_path,
                    )

        # HTTP endpoints.
        handlers: dict[str, list[Endpoint]] = defaultdict(list)
        for ep in facts.endpoints:
            handlers[ep.handler].append(ep)
        for handler, eps in handlers.items():
            labels = [f"{e.method} {e.path}" for e in eps]
            deck.add(
                f"Which HTTP endpoint(s) does the handler `{handler}` in `{rel_path}` register?",
                ", ".join(labels),
                "http_endpoint",
                rel_path,
            )
            for ep in eps:
                deck.add(
                    f"Which handler in `{rel_path}` serves the {ep.method} `{ep.path}` HTTP endpoint?",
                    ep.handler,
                    "http_endpoint",
                    rel_path,
                )
                if endpoint_file_counts[(ep.method, ep.path)] == 1:
                    deck.add(
                        f"Which repository file registers the {ep.method} `{ep.path}` HTTP endpoint?",
                        rel_path,
                        "http_endpoint",
                        rel_path,
                    )

        # CLI flags + entrypoints.
        if facts.cli_flags:
            flags_str = ", ".join(facts.cli_flags)
            deck.add(
                f"Which command-line flags are accepted or handled by `{rel_path}`?",
                flags_str,
                "cli_entrypoint",
                rel_path,
            )
            for flag in facts.cli_flags:
                if len(flag_files[flag]) == 1:
                    deck.add(
                        f"Which repository file handles the command-line flag `{flag}`?",
                        rel_path,
                        "cli_entrypoint",
                        rel_path,
                    )
        if facts.main_guard_desc:
            deck.add(
                f"How is `{rel_path}` executed as a standalone CLI entrypoint?",
                facts.main_guard_desc,
                "cli_entrypoint",
                rel_path,
            )
            if main_desc_counts[facts.main_guard_desc] == 1:
                deck.add(
                    f"Which repository file has this standalone CLI entrypoint behavior: `{_safe_quote(facts.main_guard_desc)}`?",
                    rel_path,
                    "cli_entrypoint",
                    rel_path,
                )

        # Ports (forward + reverse).
        ports = facts.ports
        if ports:
            port_list = ", ".join(str(p) for p, _ in ports)
            deck.add(
                f"Which network port numbers are configured or referenced in `{rel_path}`?",
                port_list,
                "port",
                rel_path,
            )
            for port, clue in ports:
                deck.add(
                    f"What network port number is specified in `{rel_path}` at {clue}?",
                    str(port),
                    "port",
                    rel_path,
                )
                if port_clue_counts[(port, clue)] == 1:
                    deck.add(
                        f"Which repository file is the source of this port configuration: port `{port}` at {clue}?",
                        rel_path,
                        "port",
                        rel_path,
                    )

        # Environment variables (data flow).
        env_vars = facts.env_vars
        if env_vars:
            env_desc = ", ".join(
                f"{var} (default: {_truncate(default, 50)})" if default else var
                for var, default in env_vars
            )
            deck.add(
                f"Which environment variable names does `{rel_path}` read?",
                env_desc,
                "environment_variable",
                rel_path,
            )
            for var, default in env_vars:
                if len(env_files[(var, default)]) == 1:
                    default_txt = _truncate(default, 60) if default else "no literal default"
                    deck.add(
                        f"Which repository file reads the environment variable `{var}` with {default_txt}?",
                        rel_path,
                        "environment_variable",
                        rel_path,
                    )

        # Cross-module imports + imported symbols (data flow).
        if facts.imports:
            targets = sorted(facts.imports.keys())
            deck.add(
                f"Which local repository modules does `{rel_path}` import?",
                ", ".join(targets),
                "cross_module_import",
                rel_path,
            )
            for target in targets:
                importers = sorted(imports_by_target.get(target, set()))
                deck.add(
                    f"Which repository files import the local module `{target}`?",
                    ", ".join(importers),
                    "cross_module_import",
                    target,
                )
                symbols = facts.imports[target]
                if symbols:
                    symbols_txt = ", ".join(symbols)
                    deck.add(
                        f"Which symbols does `{rel_path}` import from `{target}`?",
                        symbols_txt,
                        "cross_module_import",
                        rel_path,
                    )
                    if edge_profiles[(target, tuple(symbols))] == 1:
                        deck.add(
                            f"Which repository file imports the symbol(s) {symbols_txt} from `{target}`?",
                            rel_path,
                            "cross_module_import",
                            rel_path,
                        )

    return deck.cards


def _balanced_order(cards: list[dict[str, str]]) -> list[dict[str, str]]:
    """Interleave categories so --max-cards keeps broad coverage."""
    groups: dict[str, list[dict[str, str]]] = {}
    for card in cards:
        groups.setdefault(card["category"], []).append(card)
    ordered: list[dict[str, str]] = []
    keys = list(groups.keys())
    idx = 0
    while True:
        added = False
        for key in keys:
            bucket = groups[key]
            if idx < len(bucket):
                ordered.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return ordered


def _filter_private_cards(cards: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
    kept: list[dict[str, str]] = []
    filtered = 0
    markers = tuple(m.lower() for m in _PRIVATE_MARKERS)
    for card in cards:
        blob = " ".join(str(card.get(k, "")) for k in ("prompt", "completion", "category", "source_file")).lower()
        if any(marker in blob for marker in markers):
            filtered += 1
            continue
        kept.append(card)
    return kept, filtered


def build_deck(repo_path: Path, max_cards: int | None = None) -> dict[str, Any]:
    repo_path = Path(repo_path).resolve()
    facts_list = extract_repository(repo_path)
    raw_cards = _generate_cards(facts_list)

    # Privacy/exclusion safety net: never include excluded path markers in any card.
    safe_cards, sensitive_filtered = _filter_private_cards(raw_cards)

    bench_path = _benchmark_path(repo_path)
    questions = load_benchmark_questions(bench_path)
    leak_filter = AntiLeakFilter(questions)
    kept_cards, overlap_filtered = leak_filter.filter_cards(safe_cards)

    after_filter_count = len(kept_cards)
    ordered = _balanced_order(kept_cards)
    if max_cards is not None:
        if max_cards < 0:
            raise ValueError("max_cards must be >= 0")
        ordered = ordered[:max_cards]

    by_category = Counter(card["category"] for card in ordered)
    analyzed_langs = Counter(f.language for f in facts_list)

    return {
        "repo_path": str(repo_path),
        "files_analyzed": len(facts_list),
        "languages": dict(sorted(analyzed_langs.items())),
        # Cards entering the anti-leak filter (after privacy exclusions).
        "cards_generated": len(safe_cards),
        "cards_generated_raw": len(raw_cards),
        "cards_filtered_sensitive": sensitive_filtered,
        "cards_filtered_overlap": overlap_filtered,
        "cards_after_anti_leak": after_filter_count,
        "cards_kept": len(ordered),
        "benchmark_questions_loaded": len(questions),
        "cards_by_category": dict(sorted(by_category.items())),
        "cards": ordered,
    }


def write_deck_jsonl(cards: list[dict[str, str]], out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for card in cards:
        payload = {
            "prompt": card["prompt"],
            "completion": card["completion"],
            "category": card["category"],
            "source_file": card["source_file"],
        }
        lines.append(json.dumps(payload, ensure_ascii=False))
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a bidirectional active-recall study deck from a local code repository."
    )
    parser.add_argument(
        "--repo-path",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Repository root to analyze (defaults to this repository).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSONL path (defaults to <repo>/results/codebase_study_deck.jsonl).",
    )
    parser.add_argument(
        "--max-cards",
        type=int,
        default=None,
        help="Maximum number of cards to keep after filtering (default: unlimited).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full extraction + anti-leak filter without writing any output file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_path = args.repo_path.resolve()
    if not repo_path.is_dir():
        print(f"ERROR: repo path not found: {repo_path}", file=sys.stderr)
        return 2
    if args.max_cards is not None and args.max_cards < 0:
        print("ERROR: --max-cards must be >= 0", file=sys.stderr)
        return 2
    result = build_deck(repo_path, max_cards=args.max_cards)
    cards = result.pop("cards")
    out_path = args.out if args.out is not None else repo_path / "results" / "codebase_study_deck.jsonl"
    summary: dict[str, Any] = {
        "dry_run": bool(args.dry_run),
        **result,
        "out": None,
    }
    if not args.dry_run:
        write_deck_jsonl(cards, out_path)
        summary["out"] = str(out_path)
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
