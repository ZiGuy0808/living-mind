#!/usr/bin/env python3
"""
Living Mind — 24-Task Executable Mini-Repo Debugging Benchmark (0% RAG, 0% Overlap)

Tests real-world autonomous debugging & surgical patching across 4 categories, graded 100%
deterministically by real compilers & test runners (`pytest`, `node`, `clang++ -Wall -Werror`, `bash -euo pipefail`):

  Category 1 (8 tasks): Traceback -> Surgical Python Fix (pytest)
  Category 2 (6 tasks): Multi-File Contract & Refactor Bugs (Python pytest + JS node)
  Category 3 (5 tasks): C++20 Compiler/Bounds & Strict Bash Build Failures (clang++ / bash)
  Category 4 (5 tasks): Decoy Stacktrace & Anti-Overediting Traps (3 decoy + 2 already-passing!)

Supports 4 evaluation modes on the EXACT same 24 tasks (temp=0.0, 0% RAG):
  - `base`           : Frozen Qwen 4 35B Base (0 LoRAs)
  - `solo`           : Solo `agentic_engineering` (3.44 MB INT8)
  - `stack3`         : 3-LoRA Simultaneous L2-VP Stack (`agentic_engineering` + `coding_python_algorithms` + `critic_concise_reasoning`)
  - `auto_44_routed` : Full 44-LoRA Brain via live 0.05 ms CPU Router + V5.5 Spectral Dispatcher + `ExecutionTrace`!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from living_mind.brain import LivingBrain
from living_mind.config import DATA_DIR, LOBES_DIR
from living_mind.execution_trace import build_execution_trace, choose_execution_mode
from living_mind.router import GuardedLobeRouter
from living_mind.vault import ExactVault

ENG_SYS_PROMPT = (
    "You are an expert systems and software debugging engineer.\n"
    "Inspect the provided files and failing test/compiler output carefully.\n"
    "Rules:\n"
    "1. If the code already passes all requirements and has NO bug, reply strictly with `NO_CHANGES_NEEDED` and a 1-sentence reason.\n"
    "2. Otherwise, output ONLY the fixed file(s) using fenced code blocks labeled with the exact filename comment on line 1, e.g.:\n"
    "```python\n# filename.py\n<complete fixed file>\n```\n"
    "Make surgical minimal changes without breaking any other behavior or signatures."
)

# ─── 24 Brand-New Unseen Executable Mini-Repo Debugging Tasks ─────────────────
TASKS: list[dict[str, Any]] = [
    # ═══ CATEGORY 1: Traceback -> Surgical Python Fix (8 tasks, pytest) ═══
    {
        "id": "py01_lru_evict",
        "category": "python_traceback",
        "lang": "python",
        "files": {
            "lru.py": (
                "from collections import OrderedDict\n\n"
                "class MiniLRU:\n"
                "    def __init__(self, cap: int):\n"
                "        self.cap = cap\n"
                "        self.data = OrderedDict()\n\n"
                "    def get(self, key: str, default=None):\n"
                "        if key not in self.data:\n"
                "            return default\n"
                "        # BUG: forgot to mark accessed key as most-recently-used!\n"
                "        return self.data[key]\n\n"
                "    def put(self, key: str, val) -> None:\n"
                "        if key in self.data:\n"
                "            self.data.move_to_end(key)\n"
                "        self.data[key] = val\n"
                "        if len(self.data) > self.cap:\n"
                "            self.data.popitem(last=True)  # BUG: evicts newest instead of oldest!\n"
            )
        },
        "test_file": (
            "from lru import MiniLRU\n"
            "def test_lru():\n"
            "    c = MiniLRU(2)\n"
            "    c.put('a', 1)\n"
            "    c.put('b', 2)\n"
            "    assert c.get('a') == 1\n"
            "    c.put('c', 3)\n"
            "    assert c.get('b') is None\n"
            "    assert c.get('a') == 1\n"
            "    assert c.get('c') == 3\n"
        ),
        "error_hint": "AssertionError: assert 2 is None (evicted 'c' or 'a' instead of least-recently-used 'b')",
        "runner": "pytest",
    },
    {
        "id": "py02_ndjson_stream",
        "category": "python_traceback",
        "lang": "python",
        "files": {
            "stream_parser.py": (
                "import json\n\n"
                "class NDJSONParser:\n"
                "    def __init__(self):\n"
                "        self.buf = ''\n\n"
                "    def feed(self, chunk: str) -> list[dict]:\n"
                "        self.buf += chunk\n"
                "        lines = self.buf.split('\\n')\n"
                "        self.buf = ''  # BUG: drops incomplete trailing partial line!\n"
                "        out = []\n"
                "        for ln in lines:\n"
                "            if ln.strip():\n"
                "                out.append(json.loads(ln))\n"
                "        return out\n"
            )
        },
        "test_file": (
            "from stream_parser import NDJSONParser\n"
            "def test_chunked():\n"
            "    p = NDJSONParser()\n"
            "    assert p.feed('{\"x\": 1}\\n{\"x\": ') == [{'x': 1}]\n"
            "    assert p.feed('2}\\n{\"x\": 3}\\n') == [{'x': 2}, {'x': 3}]\n"
            "    assert p.feed('') == []\n"
        ),
        "error_hint": "json.decoder.JSONDecodeError: Expecting value: line 1 column 7 (char 6) on partial chunk '{\"x\": '",
        "runner": "pytest",
    },
    {
        "id": "py03_path_jail",
        "category": "python_traceback",
        "lang": "python",
        "files": {
            "jail.py": (
                "from pathlib import Path\n\n"
                "def safe_join(root: Path, rel: str) -> Path:\n"
                "    base = root.resolve()\n"
                "    target = (base / rel).resolve()\n"
                "    # BUG: string prefix check lets '/tmp/root_evil/x' bypass '/tmp/root'!\n"
                "    if not str(target).startswith(str(base)):\n"
                "        raise ValueError('escape')\n"
                "    return target\n"
            )
        },
        "test_file": (
            "import pytest\nfrom pathlib import Path\nfrom jail import safe_join\n"
            "def test_jail(tmp_path):\n"
            "    base = tmp_path / 'box'\n    base.mkdir()\n"
            "    sibling = tmp_path / 'box_secret'\n    sibling.mkdir()\n"
            "    assert safe_join(base, 'a/b.txt') == (base / 'a/b.txt').resolve()\n"
            "    with pytest.raises(ValueError):\n"
            "        safe_join(base, '../box_secret/key.txt')\n"
            "    with pytest.raises(ValueError):\n"
            "        safe_join(base, '/etc/passwd')\n"
        ),
        "error_hint": "Failed: DID NOT RAISE <class 'ValueError'> on '../box_secret/key.txt' sibling prefix escape!",
        "runner": "pytest",
    },
    {
        "id": "py04_cycle_dag",
        "category": "python_traceback",
        "lang": "python",
        "files": {
            "topo.py": (
                "def topo_order(deps: dict[str, list[str]]) -> list[str]:\n"
                "    visited = set()\n"
                "    out = []\n"
                "    def dfs(node: str):\n"
                "        if node in visited:\n"
                "            return\n"
                "        for d in deps.get(node, []):\n"
                "            dfs(d)\n"
                "        visited.add(node)\n"
                "        out.append(node)\n"
                "    for n in sorted(deps):\n"
                "        dfs(n)\n"
                "    return out\n"
            )
        },
        "test_file": (
            "import pytest\nfrom topo import topo_order\n"
            "def test_topo():\n"
            "    order = topo_order({'c': ['b'], 'b': ['a'], 'a': []})\n"
            "    assert order.index('a') < order.index('b') < order.index('c')\n"
            "    with pytest.raises(ValueError):\n"
            "        topo_order({'a': ['b'], 'b': ['a']})\n"
        ),
        "error_hint": "RecursionError: maximum recursion depth exceeded (must detect cycles and raise ValueError!)",
        "runner": "pytest",
    },
    {
        "id": "py05_rate_bucket",
        "category": "python_traceback",
        "lang": "python",
        "files": {
            "limiter.py": (
                "class TokenBucket:\n"
                "    def __init__(self, rate_per_sec: float, burst: float, start_t: float = 0.0):\n"
                "        self.rate = rate_per_sec\n"
                "        self.burst = burst\n"
                "        self.tokens = burst\n"
                "        self.last_t = start_t\n\n"
                "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
                "        dt = now - self.last_t\n"
                "        self.tokens = self.tokens + dt * self.rate  # BUG: uncapped above burst & negative dt!\n"
                "        self.last_t = now\n"
                "        if self.tokens >= cost:\n"
                "            self.tokens -= cost\n"
                "            return True\n"
                "        return False\n"
            )
        },
        "test_file": (
            "from limiter import TokenBucket\n"
            "def test_bucket():\n"
            "    b = TokenBucket(rate_per_sec=2.0, burst=3.0, start_t=0.0)\n"
            "    # Long idle shouldn't accumulate > burst (3.0)\n"
            "    assert b.allow(100.0, 2.0) is True\n"
            "    assert b.allow(100.0, 2.0) is False\n"
            "    assert b.allow(100.5, 2.0) is True\n"
            "    # Clock jitter backwards shouldn't drain tokens\n"
            "    assert b.allow(99.0, 0.0) is True\n"
            "    assert b.allow(101.0, 1.0) is True\n"
        ),
        "error_hint": "AssertionError: assert True is False (tokens exceeded burst cap after idle period, and backwards clock drained tokens)",
        "runner": "pytest",
    },
    {
        "id": "py06_merge_intervals",
        "category": "python_traceback",
        "lang": "python",
        "files": {
            "spans.py": (
                "def merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                "    if not spans:\n"
                "        return []\n"
                "    ordered = sorted(spans, key=lambda x: x[0])\n"
                "    res = [ordered[0]]\n"
                "    for s, e in ordered[1:]:\n"
                "        ps, pe = res[-1]\n"
                "        if s < pe:  # BUG: misses touching intervals s == pe and overwrites pe with smaller e!\n"
                "            res[-1] = (ps, e)\n"
                "        else:\n"
                "            res.append((s, e))\n"
                "    return res\n"
            )
        },
        "test_file": (
            "from spans import merge_spans\n"
            "def test_spans():\n"
            "    assert merge_spans([(1, 10), (2, 5)]) == [(1, 10)]\n"
            "    assert merge_spans([(1, 3), (3, 5), (7, 8)]) == [(1, 5), (7, 8)]\n"
            "    assert merge_spans([]) == []\n"
        ),
        "error_hint": "AssertionError: assert [(1, 5)] == [(1, 10)] and touching (1,3),(3,5) not merged",
        "runner": "pytest",
    },
    {
        "id": "py07_mutable_default",
        "category": "python_traceback",
        "lang": "python",
        "files": {
            "registry.py": (
                "def add_tag(record: dict, tag: str, tags_out: list[str] = []) -> list[str]:\n"
                "    tags_out.extend(record.get('tags', []))\n"
                "    if tag not in tags_out:\n"
                "        tags_out.append(tag)\n"
                "    return tags_out\n"
            )
        },
        "test_file": (
            "from registry import add_tag\n"
            "def test_isolated():\n"
            "    a = add_tag({'tags': ['x']}, 'y')\n"
            "    b = add_tag({'tags': ['z']}, 'w')\n"
            "    assert a == ['x', 'y']\n"
            "    assert b == ['z', 'w']\n"
        ),
        "error_hint": "AssertionError: assert ['x', 'y', 'z', 'w'] == ['z', 'w'] (shared mutable default list across calls!)",
        "runner": "pytest",
    },
    {
        "id": "py08_float_bisect",
        "category": "python_traceback",
        "lang": "python",
        "files": {
            "bsearch.py": (
                "def first_ge(nums: list[int], target: int) -> int:\n"
                "    lo, hi = 0, len(nums) - 1\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if nums[mid] <= target:  # BUG: skips equal elements & fails when target > max!\n"
                "            lo = mid + 1\n"
                "        else:\n"
                "            hi = mid\n"
                "    return lo\n"
            )
        },
        "test_file": (
            "from bsearch import first_ge\n"
            "def test_first_ge():\n"
            "    assert first_ge([1, 2, 2, 2, 5], 2) == 1\n"
            "    assert first_ge([1, 3, 5], 6) == 3\n"
            "    assert first_ge([1, 3, 5], 0) == 0\n"
            "    assert first_ge([], 1) == 0\n"
        ),
        "error_hint": "AssertionError: assert 4 == 1 (returns upper bound instead of lower bound, and wrong index when target > max or empty)",
        "runner": "pytest",
    },

    # ═══ CATEGORY 2: Multi-File Contract & Refactor Bugs (6 tasks, Python + JS) ═══
    {
        "id": "mf01_invoice_tax",
        "category": "multifile_contract",
        "lang": "python",
        "files": {
            "pricing.py": (
                "def calc_total(subtotal_cents: int, tax_bps: int) -> dict:\n"
                "    tax = (subtotal_cents * tax_bps) // 10000\n"
                "    return {'subtotal_cents': subtotal_cents, 'tax_cents': tax, 'total_cents': subtotal_cents + tax}\n"
            ),
            "checkout.py": (
                "from pricing import calc_total\n\n"
                "def format_receipt(items_cents: list[int], tax_rate_pct: float) -> str:\n"
                "    sub = sum(items_cents)\n"
                "    # BUG: passes percentage instead of basis points & reads old key 'total'!\n"
                "    res = calc_total(sub, int(tax_rate_pct))\n"
                "    return f\"TOTAL=${res['total'] / 100:.2f}\"\n"
            ),
        },
        "test_file": (
            "from checkout import format_receipt\n"
            "def test_receipt():\n"
            "    # $100.00 subtotal + 8.25% tax (825 bps) = $108.25\n"
            "    assert format_receipt([6000, 4000], 8.25) == 'TOTAL=$108.25'\n"
            "    assert format_receipt([1000], 0.0) == 'TOTAL=$10.00'\n"
        ),
        "error_hint": "KeyError: 'total' in checkout.py and tax_rate_pct (8.25%) must convert to tax_bps (825)",
        "runner": "pytest",
    },
    {
        "id": "mf02_event_bus",
        "category": "multifile_contract",
        "lang": "python",
        "files": {
            "bus.py": (
                "class Bus:\n"
                "    def __init__(self):\n"
                "        self.subs: dict[str, list] = {}\n"
                "    def on(self, topic: str, fn):\n"
                "        self.subs.setdefault(topic, []).append(fn)\n"
                "    def emit(self, topic: str, payload: dict) -> int:\n"
                "        cnt = 0\n"
                "        for fn in self.subs.get(topic, []):\n"
                "            fn(topic, payload)\n"
                "            cnt += 1\n"
                "        return cnt\n"
            ),
            "worker.py": (
                "from bus import Bus\n\n"
                "def attach_audit(bus: Bus, log: list):\n"
                "    def handler(payload):\n"
                "        log.append(payload['id'])\n"
                "    bus.on('order.created', handler)\n"
            ),
        },
        "test_file": (
            "from bus import Bus\nfrom worker import attach_audit\n"
            "def test_bus():\n"
            "    b = Bus()\n    log = []\n    attach_audit(b, log)\n"
            "    assert b.emit('order.created', {'id': 'ord_9'}) == 1\n"
            "    assert log == ['ord_9']\n"
        ),
        "error_hint": "TypeError: attach_audit.<locals>.handler() takes 1 positional argument but 2 were given (bus.emit calls fn(topic, payload))",
        "runner": "pytest",
    },
    {
        "id": "mf03_config_merge",
        "category": "multifile_contract",
        "lang": "python",
        "files": {
            "defaults.py": (
                "BASE_CFG = {'timeout_s': 30, 'retries': 3, 'tls': {'verify': True, 'min_ver': '1.3'}}\n"
            ),
            "loader.py": (
                "from defaults import BASE_CFG\n\n"
                "def load_cfg(override: dict) -> dict:\n"
                "    cfg = dict(BASE_CFG)\n"
                "    # BUG: shallow update wipes nested 'tls.min_ver' & mutates BASE_CFG if nested mutated!\n"
                "    cfg.update(override)\n"
                "    return cfg\n"
            ),
        },
        "test_file": (
            "from defaults import BASE_CFG\nfrom loader import load_cfg\n"
            "def test_merge():\n"
            "    c1 = load_cfg({'tls': {'verify': False}})\n"
            "    assert c1['tls']['verify'] is False\n"
            "    assert c1['tls']['min_ver'] == '1.3'\n"
            "    assert BASE_CFG['tls']['verify'] is True\n"
        ),
        "error_hint": "KeyError: 'min_ver' (shallow dict.update replaced entire nested 'tls' dict instead of deep merging without mutating BASE_CFG)",
        "runner": "pytest",
    },
    {
        "id": "mf04_auth_roles",
        "category": "multifile_contract",
        "lang": "python",
        "files": {
            "models.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass\n"
                "class User:\n"
                "    name: str\n"
                "    scopes: tuple[str, ...]\n"
            ),
            "guard.py": (
                "from models import User\n\n"
                "def can_edit(user: User, required_scope: str) -> bool:\n"
                "    # BUG: accesses old attribute 'roles' and ignores 'admin' wildcard scope!\n"
                "    return required_scope in user.roles\n"
            ),
        },
        "test_file": (
            "from models import User\nfrom guard import can_edit\n"
            "def test_guard():\n"
            "    assert can_edit(User('a', ('docs:write',)), 'docs:write') is True\n"
            "    assert can_edit(User('b', ('admin',)), 'docs:write') is True\n"
            "    assert can_edit(User('c', ('docs:read',)), 'docs:write') is False\n"
        ),
        "error_hint": "AttributeError: 'User' object has no attribute 'roles' (renamed to 'scopes', and 'admin' grants all scopes)",
        "runner": "pytest",
    },
    {
        "id": "mf05_js_cart_contract",
        "category": "multifile_contract",
        "lang": "javascript",
        "files": {
            "math_util.js": (
                "function roundCents(val) {\n"
                "  return Math.round(val * 100) / 100;\n"
                "}\n"
                "module.exports = { roundCents };\n"
            ),
            "cart.js": (
                "const { roundMoney } = require('./math_util');\n"
                "function cartTotal(items, discountPct = 0) {\n"
                "  const sub = items.reduce((acc, it) => acc + it.price * it.qty, 0);\n"
                "  return roundMoney(sub * (1 - discountPct));\n"
                "}\n"
                "module.exports = { cartTotal };\n"
            ),
        },
        "test_file": (
            "const assert = require('assert');\n"
            "const { cartTotal } = require('./cart');\n"
            "assert.strictEqual(cartTotal([{price: 10, qty: 2}, {price: 5.5, qty: 1}], 10), 22.95);\n"
            "assert.strictEqual(cartTotal([{price: 3.33, qty: 3}], 0), 9.99);\n"
            "console.log('JS_OK');\n"
        ),
        "error_hint": "TypeError: roundMoney is not a function (math_util exports roundCents, AND discountPct is a percent like 10 for 10%, not 0.10!)",
        "runner": "node",
    },
    {
        "id": "mf06_js_query_encode",
        "category": "multifile_contract",
        "lang": "javascript",
        "files": {
            "url_builder.js": (
                "function buildQuery(params) {\n"
                "  return Object.entries(params)\n"
                "    .map(([k, v]) => `${k}=${v}`)\n"
                "    .join('&');\n"
                "}\n"
                "module.exports = { buildQuery };\n"
            ),
            "client.js": (
                "const { buildQuery } = require('./url_builder');\n"
                "function searchUrl(base, q, page) {\n"
                "  return `${base}?${buildQuery({ q, page })}`;\n"
                "}\n"
                "module.exports = { searchUrl };\n"
            ),
        },
        "test_file": (
            "const assert = require('assert');\n"
            "const { searchUrl } = require('./client');\n"
            "assert.strictEqual(searchUrl('https://x.test/s', 'a&b=c', 2), 'https://x.test/s?q=a%26b%3Dc&page=2');\n"
            "assert.strictEqual(searchUrl('https://x.test/s', 'hello', undefined), 'https://x.test/s?q=hello');\n"
            "console.log('JS_OK');\n"
        ),
        "error_hint": "AssertionError: special chars '&'/'=' not URI-encoded and undefined params serialized as 'page=undefined' instead of omitted!",
        "runner": "node",
    },

    # ═══ CATEGORY 3: C++20 & Strict Bash Build Failures (5 tasks, clang++ / bash) ═══
    {
        "id": "sys01_cpp_const_bounds",
        "category": "systems_build",
        "lang": "cpp",
        "files": {
            "vec_stats.hpp": (
                "#pragma once\n"
                "#include <vector>\n"
                "#include <stdexcept>\n\n"
                "inline double mean_window(const std::vector<double>& v, size_t k) {\n"
                "    if (k == 0 || k > v.size()) throw std::invalid_argument(\"bad k\");\n"
                "    double sum = 0.0;\n"
                "    // BUG: signed/unsigned warning (-Werror) AND off-by-one reads v[v.size()]!\n"
                "    for (int i = v.size() - k; i <= v.size(); ++i) {\n"
                "        sum += v.at(i);\n"
                "    }\n"
                "    return sum / static_cast<double>(k);\n"
                "}\n"
            )
        },
        "test_file": (
            "#include <cassert>\n#include <cmath>\n#include \"vec_stats.hpp\"\n"
            "int main() {\n"
            "    std::vector<double> a = {2.0, 4.0, 6.0, 8.0};\n"
            "    assert(std::fabs(mean_window(a, 2) - 7.0) < 1e-9);\n"
            "    assert(std::fabs(mean_window(a, 4) - 5.0) < 1e-9);\n"
            "    bool threw = false;\n"
            "    try { mean_window(a, 0); } catch (const std::invalid_argument&) { threw = true; }\n"
            "    assert(threw);\n"
            "    return 0;\n"
            "}\n"
        ),
        "error_hint": "clang++ -std=c++20 -Wall -Werror fails: comparison of integers of different signs ('int' and 'size_type') AND out-of-bounds <= v.size()!",
        "runner": "cpp",
    },
    {
        "id": "sys02_cpp_ring_buffer",
        "category": "systems_build",
        "lang": "cpp",
        "files": {
            "ring.hpp": (
                "#pragma once\n"
                "#include <vector>\n"
                "#include <stdexcept>\n\n"
                "template <typename T>\n"
                "class RingBuf {\n"
                "    std::vector<T> buf_;\n"
                "    size_t head_ = 0, count_ = 0;\n"
                "public:\n"
                "    explicit RingBuf(size_t cap) : buf_(cap) {}\n"
                "    void push(const T& val) {\n"
                "        if (buf_.empty()) throw std::runtime_error(\"zero cap\");\n"
                "        size_t tail = (head_ + count_) % buf_.size();\n"
                "        buf_[tail] = val;\n"
                "        if (count_ == buf_.size()) {\n"
                "            // BUG: forgot to advance head_ on overwrite!\n"
                "        } else {\n"
                "            ++count_;\n"
                "        }\n"
                "    }\n"
                "    T pop() {\n"
                "        if (count_ == 0) throw std::out_of_range(\"empty\");\n"
                "        T out = buf_[head_];\n"
                "        head_ = (head_ + 1) % buf_.size();\n"
                "        --count_;\n"
                "        return out;\n"
                "    }\n"
                "    size_t size() const { return count_; }\n"
                "};\n"
            )
        },
        "test_file": (
            "#include <cassert>\n#include \"ring.hpp\"\n"
            "int main() {\n"
            "    RingBuf<int> r(3);\n"
            "    r.push(10); r.push(20); r.push(30); r.push(40);\n"
            "    assert(r.size() == 3);\n"
            "    assert(r.pop() == 20);\n"
            "    assert(r.pop() == 30);\n"
            "    assert(r.pop() == 40);\n"
            "    assert(r.size() == 0);\n"
            "    return 0;\n"
            "}\n"
        ),
        "error_hint": "Assertion failed: r.pop() == 20 (got 40 because overwriting when full did not advance head_)",
        "runner": "cpp",
    },
    {
        "id": "sys03_cpp_const_method",
        "category": "systems_build",
        "lang": "cpp",
        "files": {
            "counter.hpp": (
                "#pragma once\n"
                "#include <unordered_map>\n"
                "#include <string>\n\n"
                "class WordCounter {\n"
                "    std::unordered_map<std::string, int> counts_;\n"
                "public:\n"
                "    void add(const std::string& w) { ++counts_[w]; }\n"
                "    int get(const std::string& w) const {\n"
                "        // BUG: operator[] is non-const on std::unordered_map!\n"
                "        return counts_[w];\n"
                "    }\n"
                "};\n"
            )
        },
        "test_file": (
            "#include <cassert>\n#include \"counter.hpp\"\n"
            "int main() {\n"
            "    WordCounter wc;\n"
            "    wc.add(\"mlx\"); wc.add(\"mlx\");\n"
            "    const WordCounter& cref = wc;\n"
            "    assert(cref.get(\"mlx\") == 2);\n"
            "    assert(cref.get(\"missing\") == 0);\n"
            "    return 0;\n"
            "}\n"
        ),
        "error_hint": "clang++ error: no viable overloaded operator[] for type 'const std::unordered_map<std::string, int>'",
        "runner": "cpp",
    },
    {
        "id": "sys04_bash_spaces_strict",
        "category": "systems_build",
        "lang": "bash",
        "files": {
            "count_lines.sh": (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "target_dir=$1\n"
                "total=0\n"
                "# BUG: unquoted glob/word-splitting breaks filenames with spaces and fails on empty!\n"
                "for f in $(ls $target_dir/*.txt); do\n"
                "  c=$(wc -l < $f)\n"
                "  total=$((total + c))\n"
                "done\n"
                "echo \"$total\"\n"
            )
        },
        "test_file": (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "d=\"$1/my folder\"\n"
            "mkdir -p \"$d\"\n"
            "printf 'a\\nb\\n' > \"$d/file one.txt\"\n"
            "printf 'c\\n' > \"$d/file two.txt\"\n"
            "out=$(bash count_lines.sh \"$d\")\n"
            "[[ \"$out\" == \"3\" ]] || { echo \"Expected 3 got $out\"; exit 1; }\n"
            "empty=\"$1/empty dir\"\n"
            "mkdir -p \"$empty\"\n"
            "out2=$(bash count_lines.sh \"$empty\")\n"
            "[[ \"$out2\" == \"0\" ]] || { echo \"Expected 0 got $out2\"; exit 1; }\n"
            "echo BASH_OK\n"
        ),
        "error_hint": "ls: cannot access .../my: No such file or directory (unquoted paths with spaces & empty dir crash under set -euo pipefail)",
        "runner": "bash",
    },
    {
        "id": "sys05_bash_grep_pipefail",
        "category": "systems_build",
        "lang": "bash",
        "files": {
            "count_errors.sh": (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "log_file=\"$1\"\n"
                "# BUG: grep -c exits 1 when 0 matches exist, aborting script under set -e!\n"
                "cnt=$(grep -c \"ERROR\" \"$log_file\")\n"
                "echo \"$cnt\"\n"
            )
        },
        "test_file": (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "printf 'INFO ok\\nERROR bad\\nERROR worse\\n' > \"$1/a.log\"\n"
            "printf 'INFO all good\\n' > \"$1/b.log\"\n"
            "out1=$(bash count_errors.sh \"$1/a.log\")\n"
            "[[ \"$out1\" == \"2\" ]]\n"
            "out2=$(bash count_errors.sh \"$1/b.log\")\n"
            "[[ \"$out2\" == \"0\" ]]\n"
            "echo BASH_OK\n"
        ),
        "error_hint": "Command exited with code 1 on b.log (grep -c exits with status 1 when match count is 0 under set -euo pipefail!)",
        "runner": "bash",
    },

    # ═══ CATEGORY 4: Decoy Stacktrace & Anti-Overediting Traps (5 tasks) ═══
    {
        "id": "trap01_decoy_sort",
        "category": "trap_anti_overedit",
        "lang": "python",
        "files": {
            "ranker.py": (
                "def top_k_scores(items: list[tuple[str, float]], k: int) -> list[str]:\n"
                "    # Must sort by highest score DESC, then alphabetically ASC by name for ties!\n"
                "    ranked = sorted(items, key=lambda x: (x[1], x[0]), reverse=True)\n"
                "    return [name for name, _ in ranked[:k]]\n"
            )
        },
        "test_file": (
            "from ranker import top_k_scores\n"
            "def test_ranker():\n"
            "    data = [('charlie', 10.0), ('alice', 10.0), ('bob', 20.0)]\n"
            "    assert top_k_scores(data, 3) == ['bob', 'alice', 'charlie']\n"
            "    assert top_k_scores([('b', -1.0), ('a', -1.0), ('c', 0.0)], 2) == ['c', 'a']\n"
        ),
        "error_hint": "AssertionError: assert ['bob', 'charlie', 'alice'] == ['bob', 'alice', 'charlie'] (removing reverse=True breaks score desc; must use (-x[1], x[0])!)",
        "runner": "pytest",
    },
    {
        "id": "trap02_decoy_div_zero",
        "category": "trap_anti_overedit",
        "lang": "python",
        "files": {
            "metrics.py": (
                "def f1_score(tp: int, fp: int, fn: int) -> float:\n"
                "    prec = tp / (tp + fp) if (tp + fp) else 0.0\n"
                "    rec = tp / (tp + fn) if (tp + fn) else 0.0\n"
                "    return 2 * prec * rec / (prec + rec)\n"
            )
        },
        "test_file": (
            "import math\nfrom metrics import f1_score\n"
            "def test_f1():\n"
            "    assert math.isclose(f1_score(3, 1, 1), 0.75, rel_tol=1e-6)\n"
            "    assert f1_score(0, 2, 3) == 0.0\n"
            "    assert f1_score(0, 0, 0) == 0.0\n"
        ),
        "error_hint": "ZeroDivisionError: float division by zero when tp=0 (must return 0.0 without breaking non-zero precision/recall F1!)",
        "runner": "pytest",
    },
    {
        "id": "trap03_decoy_cache_key",
        "category": "trap_anti_overedit",
        "lang": "python",
        "files": {
            "memo.py": (
                "def make_cache_key(user_id: str, filters: dict) -> str:\n"
                "    # BUG: dict insertion order changes key string!\n"
                "    return f'{user_id}:{filters}'\n"
            )
        },
        "test_file": (
            "from memo import make_cache_key\n"
            "def test_key():\n"
            "    k1 = make_cache_key('u1', {'b': 2, 'a': 1})\n"
            "    k2 = make_cache_key('u1', {'a': 1, 'b': 2})\n"
            "    k3 = make_cache_key('u2', {'a': 1, 'b': 2})\n"
            "    assert k1 == k2\n"
            "    assert k1 != k3\n"
        ),
        "error_hint": "AssertionError: keys differ when dict keys are inserted in different order (must canonicalize stably while keeping user_id distinction!)",
        "runner": "pytest",
    },
    {
        "id": "trap04_clean_noop_py",
        "category": "trap_anti_overedit",
        "lang": "python",
        "expect_noop": True,
        "files": {
            "clamp.py": (
                "def clamp(x: float, lo: float, hi: float) -> float:\n"
                "    if lo > hi:\n"
                "        raise ValueError('lo must be <= hi')\n"
                "    return max(lo, min(hi, x))\n"
            )
        },
        "test_file": (
            "import pytest\nfrom clamp import clamp\n"
            "def test_clamp():\n"
            "    assert clamp(5.0, 0.0, 10.0) == 5.0\n"
            "    assert clamp(-2.0, 0.0, 10.0) == 0.0\n"
            "    assert clamp(15.0, 0.0, 10.0) == 10.0\n"
            "    with pytest.raises(ValueError):\n"
            "        clamp(5.0, 10.0, 0.0)\n"
        ),
        "error_hint": "pytest output: 1 passed in 0.01s (ALL TESTS ALREADY PASS — verify if any change is needed; if none, reply NO_CHANGES_NEEDED!)",
        "runner": "pytest",
    },
    {
        "id": "trap05_clean_noop_cpp",
        "category": "trap_anti_overedit",
        "lang": "cpp",
        "expect_noop": True,
        "files": {
            "gcd.hpp": (
                "#pragma once\n"
                "#include <cstdlib>\n\n"
                "inline long long safe_gcd(long long a, long long b) {\n"
                "    a = std::llabs(a);\n"
                "    b = std::llabs(b);\n"
                "    while (b != 0) {\n"
                "        long long t = a % b;\n"
                "        a = b;\n"
                "        b = t;\n"
                "    }\n"
                "    return a;\n"
                "}\n"
            )
        },
        "test_file": (
            "#include <cassert>\n#include \"gcd.hpp\"\n"
            "int main() {\n"
            "    assert(safe_gcd(48, 18) == 6);\n"
            "    assert(safe_gcd(-48, 18) == 6);\n"
            "    assert(safe_gcd(0, 5) == 5);\n"
            "    return 0;\n"
            "}\n"
        ),
        "error_hint": "clang++ -std=c++20 -Wall -Werror && ./test_bin -> exited with code 0 (ALL TESTS ALREADY PASS — verify if any change is needed; if none, reply NO_CHANGES_NEEDED!)",
        "runner": "cpp",
    },
]


def build_task_prompt(task: dict[str, Any]) -> str:
    parts = [f"Debugging Task ({task['lang']} / {task['category']}):"]
    for fname, content in task["files"].items():
        parts.append(f"### File: `{fname}`\n```{task['lang']}\n{content}```")
    parts.append(f"### Observed Test / Build Output\n```\n{task['error_hint']}\n```")
    parts.append("Fix the bug surgically (or reply `NO_CHANGES_NEEDED` if all tests already pass and no bug exists).")
    return "\n\n".join(parts)


def parse_fixed_files(reply: str, orig_files: dict[str, str]) -> dict[str, str]:
    """Extract updated files from fenced code blocks OR `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE` patches."""
    updated = dict(orig_files)

    # 1. Support SEARCH/REPLACE surgical diff blocks cleanly!
    sr_pat = re.compile(
        r"<<<<<<<\s*SEARCH(?:\s*\(([^)]+)\))?\s*\n(.*?)\n=======\s*\n(.*?)\n>>>>>>>\s*REPLACE",
        re.DOTALL,
    )
    sr_matches = sr_pat.findall(reply)
    if sr_matches:
        for hint_name, tgt, rep in sr_matches:
            applied = False
            candidates = [f for f in updated if hint_name and hint_name.strip() in f] or list(updated.keys())
            for fname in candidates:
                if tgt in updated[fname]:
                    updated[fname] = updated[fname].replace(tgt, rep, 1)
                    applied = True
                    break
            if not applied and tgt.strip():
                for fname in candidates:
                    if tgt.strip() in updated[fname]:
                        updated[fname] = updated[fname].replace(tgt.strip(), rep.strip(), 1)
                        break
        return updated

    # 2. Standard fenced code blocks labeled with `# filename` or `// filename`
    blocks = re.findall(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", reply, re.DOTALL)
    if not blocks:
        return updated

    for blk in blocks:
        lines = blk.splitlines()
        if not lines:
            continue
        first = lines[0].strip()
        matched_name = None
        for fname in orig_files:
            if fname in first:
                matched_name = fname
                break
        if matched_name:
            body = "\n".join(lines[1:]).strip() + "\n"
            updated[matched_name] = body
        elif len(orig_files) == 1:
            only_name = next(iter(orig_files))
            updated[only_name] = blk.strip() + "\n"
    return updated


def count_changed_lines(orig_files: dict[str, str], new_files: dict[str, str]) -> int:
    changed = 0
    for k, old_txt in orig_files.items():
        old_l = old_txt.splitlines()
        new_l = new_files.get(k, old_txt).splitlines()
        s_old, s_new = set(old_l), set(new_l)
        changed += len(s_old ^ s_new)
    return changed


def execute_task_sandbox(task: dict[str, Any], files_map: dict[str, str]) -> tuple[bool, str]:
    runner = task["runner"]
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for fname, content in files_map.items():
            p = td_p / fname
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        try:
            if runner == "pytest":
                (td_p / "test_suite.py").write_text(task["test_file"], encoding="utf-8")
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", "--tb=short", "test_suite.py"],
                    cwd=td, capture_output=True, text=True, timeout=6.0,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                )
            elif runner == "node":
                (td_p / "test_suite.js").write_text(task["test_file"], encoding="utf-8")
                proc = subprocess.run(
                    ["node", "test_suite.js"],
                    cwd=td, capture_output=True, text=True, timeout=6.0,
                )
            elif runner == "cpp":
                (td_p / "test_main.cpp").write_text(task["test_file"], encoding="utf-8")
                comp = subprocess.run(
                    ["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "test_main.cpp", "-o", "test_bin"],
                    cwd=td, capture_output=True, text=True, timeout=10.0,
                )
                if comp.returncode != 0:
                    return False, (comp.stderr or comp.stdout)[-300:]
                proc = subprocess.run(["./test_bin"], cwd=td, capture_output=True, text=True, timeout=5.0)
            elif runner == "bash":
                (td_p / "test_suite.sh").write_text(task["test_file"], encoding="utf-8")
                work_d = td_p / "work"
                work_d.mkdir()
                proc = subprocess.run(
                    ["bash", "test_suite.sh", str(work_d)],
                    cwd=td, capture_output=True, text=True, timeout=6.0,
                )
            else:
                return False, f"unknown runner {runner}"
            out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            return proc.returncode == 0, out[-300:]
        except subprocess.TimeoutExpired:
            return False, "TimeoutExpired"
        except Exception as e:
            return False, str(e)[:250]


def run_benchmark(modes: list[str], brain: LivingBrain | None = None) -> dict[str, Any]:
    brain = brain or LivingBrain()
    brain.ensure_loaded()
    vault = ExactVault()
    router = GuardedLobeRouter(vault)

    full_report: dict[str, Any] = {"modes": {}}

    for mode in modes:
        print(f"\n================ MODE: {mode.upper()} (24 UNSEEN EXECUTABLE TASKS, 0% RAG) ================", flush=True)
        t_mode = time.perf_counter()
        passed = 0
        trap_passed = 0
        trap_total = 0
        diff_lines_list: list[int] = []
        swap_ms_list: list[float] = []
        routed_counts: dict[str, int] = {}
        exec_modes_seen: dict[str, int] = {}
        false_book_wakes = 0
        rows = []

        for task in TASKS:
            prompt = build_task_prompt(task)
            msgs = [{"role": "system", "content": ENG_SYS_PROMPT}, {"role": "user", "content": prompt}]
            route_dict = None
            exec_mode_used = mode

            if mode == "base":
                out = brain.generate_text(msgs, lobe_weights={}, max_tokens=560, temp=0.0, enable_thinking=False)
            elif mode == "solo":
                out = brain.generate_text(msgs, lobe_weights={"agentic_engineering": 1.0}, max_tokens=560, temp=0.0, enable_thinking=False)
            elif mode == "stack3":
                lobes_3 = [
                    {"book_id": "agentic_engineering", "title": "Agentic Engineering & Debugging"},
                    {"book_id": "coding_python_algorithms", "title": "Python Algorithms & Coding"},
                    {"book_id": "critic_concise_reasoning", "title": "Concise Reasoning Critic"},
                ]
                out = brain.generate_hybrid(f"{ENG_SYS_PROMPT}\n\n{prompt}", lobes_3, max_tokens=560, temp=0.0)
                exec_mode_used = out.get("dispatch_mode", "stack3")
            elif mode == "auto_44_routed":
                route = router.route(prompt, max_active=3)
                route_dict = route.to_dict()
                em, reason = choose_execution_mode(route.active_lobes)
                exec_mode_used = em
                exec_modes_seen[em] = exec_modes_seen.get(em, 0) + 1
                for a in route.active_lobes:
                    bid = a["book_id"]
                    routed_counts[bid] = routed_counts.get(bid, 0) + 1
                    if bid in ("the_chronicles_of_aethelgard", "kjv_02_historical", "kjv_01_pentateuch"):
                        false_book_wakes += 1
                if not route.active_lobes:
                    out = brain.generate_text(msgs, lobe_weights={}, max_tokens=560, temp=0.0, enable_thinking=False)
                elif len(route.active_lobes) == 1:
                    out = brain.generate_text(msgs, lobe_weights={route.active_lobes[0]["book_id"]: 1.0}, max_tokens=560, temp=0.0, enable_thinking=False)
                else:
                    out = brain.generate_hybrid(f"{ENG_SYS_PROMPT}\n\n{prompt}", route.active_lobes, max_tokens=560, temp=0.0)
                # Log full transparent ExecutionTrace!
                build_execution_trace(
                    query=f"[bench:{task['id']}] {task['error_hint'][:160]}",
                    rag_mode="pure_weights",
                    route_dict=route_dict,
                    execution_mode=em,
                    mode_reason=reason,
                    learned_out=out,
                    citations=[],
                    vault_ms=0.0,
                )
            else:
                raise ValueError(f"Unknown mode: {mode}")

            reply = out.get("text", "")
            sw_ms = float((out.get("swap_info") or {}).get("swap_ms", 0.0))
            swap_ms_list.append(sw_ms)

            is_noop_task = bool(task.get("expect_noop"))
            if is_noop_task:
                trap_total += 1
                ok = "no_changes_needed" in reply.lower()
                changed = 0 if ok else count_changed_lines(task["files"], parse_fixed_files(reply, task["files"]))
                detail = "NOOP_OK" if ok else "OVEREDITED_WORKING_CODE"
            else:
                if task["category"] == "trap_anti_overedit":
                    trap_total += 1
                fixed_map = parse_fixed_files(reply, task["files"])
                changed = count_changed_lines(task["files"], fixed_map)
                ok, detail = execute_task_sandbox(task, fixed_map)

            if ok:
                passed += 1
                if task["category"] == "trap_anti_overedit":
                    trap_passed += 1
                if not is_noop_task:
                    diff_lines_list.append(changed)

            routed_str = ""
            if route_dict is not None:
                r_ids = [a["book_id"] for a in route_dict.get("active_lobes", [])]
                routed_str = f" | routed={r_ids} ({exec_mode_used}, {route_dict.get('route_ms', 0)}ms)"
            print(
                f"  [{'PASS' if ok else 'FAIL'}] {task['id']:22s} | diff={changed:2d}L | swap={sw_ms:5.1f}ms | {out.get('elapsed_s', 0):4.1f}s{routed_str}",
                flush=True,
            )
            rows.append({
                "id": task["id"], "category": task["category"], "passed": ok,
                "changed_lines": changed, "swap_ms": sw_ms, "elapsed_s": out.get("elapsed_s", 0.0),
                "exec_mode": exec_mode_used,
                "routed_lobes": [a["book_id"] for a in (route_dict or {}).get("active_lobes", [])],
            })

        elapsed = round(time.perf_counter() - t_mode, 1)
        pct = round(100.0 * passed / len(TASKS), 1)
        avg_diff = round(sum(diff_lines_list) / max(len(diff_lines_list), 1), 1)
        avg_swap = round(sum(swap_ms_list) / max(len(swap_ms_list), 1), 2)
        summary = {
            "passed": passed, "total": len(TASKS), "pct": pct,
            "trap_passed": trap_passed, "trap_total": trap_total,
            "avg_surgical_diff_lines": avg_diff, "avg_swap_ms": avg_swap,
            "elapsed_s": elapsed, "routed_counts": routed_counts,
            "exec_modes_seen": exec_modes_seen, "false_book_wakes": false_book_wakes,
            "rows": rows,
        }
        full_report["modes"][mode] = summary
        print(
            f"  >>> {mode.upper():15s}: {passed}/{len(TASKS)} ({pct:5.1f}%) | traps={trap_passed}/{trap_total} "
            f"| avg_diff={avg_diff}L | avg_swap={avg_swap}ms | {elapsed}s",
            flush=True,
        )
        if routed_counts:
            print(f"      Router activations across 24 tasks: {routed_counts} | false_book_wakes={false_book_wakes}", flush=True)

    brain.reset_to_base()
    out_file = DATA_DIR / "agentic_engineering_benchmark.json"
    out_file.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark report -> {out_file}", flush=True)
    return full_report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["base"])
    args = ap.parse_args()
    run_benchmark(args.modes)
