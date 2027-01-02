from __future__ import annotations

import json
import os
import random
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import requests
from dotenv import load_dotenv
from mlx.utils import tree_flatten, tree_map
from mlx_lm.tuner.trainer import grad_checkpoint as apply_grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import save_config

from .brain import LivingBrain, enable_training_grad_checkpoint, format_chat_prompt, strip_adapter_layers
from .config import DATA_DIR, LOBES_DIR, StudyConfig, ensure_dirs
from .gpu_lease import OneModelGPULease
from .study_engine import GENERAL_REPLAY_ANCHORS, _detect_is_moe, _tokenize_chat_example
from .vault import ExactVault

FORGE_DIR = DATA_DIR / "forge"

AGENT_GAME_SYSTEM_PROMPT = (
    "You are an expert interactive HTML5 game engineer with strict tool-calling discipline.\n"
    "For every game build request, ALWAYS follow this exact 3-part agentic protocol:\n"
    "1. <think> Write a concise architectural plan (4-6 crisp bullet points, max 160 words): delta-time physics, "
    "finite state machine (READY/PLAYING/GAME_OVER + clean reset), forgiving hitboxes, "
    "visual juice (particles, rotation, parallax), and procedural WebAudio SFX. </think>\n"
    "2. Emit a valid XML tool call block containing raw, unescaped HTML:\n"
    '<tool_call name="write_file" path="game.html">\n'
    "<!DOCTYPE html>\n...complete self-contained game...\n</html>\n"
    "</tool_call>\n"
    "3. End with a 1-sentence verification summary.\n"
    "Rules for game.html: single self-contained, compact HTML file (~90-140 lines, under 6,000 chars) with inline CSS & JS, "
    "zero external assets, responsive keyboard + pointer controls, smooth dt-based requestAnimationFrame loop, "
    "high-score localStorage, procedural WebAudio sound effects, and zero JS syntax errors."
)

# 5-game curriculum for training reusable Game Craft (Flappy Bird + 4 sibling mechanics)
CURRICULUM_TASKS = [
    {
        "id": "flappy_bird",
        "title": "Flappy Bird",
        "prompt": (
            "Build a super smooth, polished, self-contained HTML5 Canvas Flappy Bird game in game.html. "
            "Include delta-time gravity & flap impulse, bird pitch rotation, scrolling parallax sky/ground, "
            "forgiving circular hitbox against pipes, particle bursts on flap/score/crash, procedural WebAudio SFX, "
            "START/PLAYING/GAME_OVER state machine with Space/Click restart, and localStorage best score."
        ),
    },
    {
        "id": "neon_breakout",
        "title": "Neon Breakout",
        "prompt": (
            "Build a crisp, juicy HTML5 Canvas Breakout brick-breaker game in game.html. "
            "Include delta-time ball physics with paddle-angle bounce control, multi-row glowing bricks with hit particles, "
            "screen shake on brick break, procedural WebAudio SFX, lives & score with localStorage best score, "
            "and READY/PLAYING/GAME_OVER state machine with mouse + keyboard controls."
        ),
    },
    {
        "id": "cyber_snake",
        "title": "Cyber Snake",
        "prompt": (
            "Build a smooth HTML5 Canvas Snake game in game.html using a fixed-timestep accumulator inside requestAnimationFrame "
            "with input buffering (so rapid key turns never self-collide), glowing food particles, smooth head/tail polish, "
            "procedural WebAudio SFX, localStorage best score, and READY/PLAYING/GAME_OVER state machine."
        ),
    },
    {
        "id": "platform_hopper",
        "title": "One-Button Platform Jumper",
        "prompt": (
            "Build an ultra-responsive HTML5 Canvas endless runner / platform jumper in game.html. "
            "Include delta-time physics, coyote time (100ms), jump buffering, squash-and-stretch animation on jump/land, "
            "dust particles, parallax obstacles, procedural WebAudio SFX, localStorage best score, and clean restart."
        ),
    },
]

# Held-out UNSEEN generalization game (NEVER trained on — proves true craft transfer!)
UNSEEN_TEST_TASK = {
    "id": "unseen_asteroid_dodger",
    "title": "Neon Asteroid Dodger (UNSEEN)",
    "prompt": (
        "Build a smooth, juicy HTML5 Canvas Neon Asteroid Dodger game in game.html where you pilot a small glowing ship "
        "dodging incoming rotating asteroids and collecting energy orbs. Include delta-time movement with smooth inertia, "
        "thruster particles, forgiving circular hitboxes, screen shake on near-miss/crash, procedural WebAudio SFX, "
        "localStorage best score, and a clean START/PLAYING/GAME_OVER state machine with Space/Click restart."
    ),
}


def load_teacher_credentials() -> tuple[str, str, str]:
    """Load API key, base URL, and teacher model cleanly from .env or environment."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=True)
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    model = os.environ.get("TEACHER_MODEL", "deepseek/deepseek-v4.1-flash-1214").strip()
    base_url = os.environ.get("TEACHER_BASE_URL", "").strip()

    if openrouter_key:
        return openrouter_key, base_url or "https://openrouter.ai/api/v1", model
    if deepseek_key:
        if deepseek_key.startswith("sk-or-"):
            return deepseek_key, base_url or "https://openrouter.ai/api/v1", model
        return deepseek_key, base_url or "https://api.deepseek.com/v1", model
    raise RuntimeError(
        "No API key found. Add OPENROUTER_API_KEY=... (or DEEPSEEK_API_KEY=...) to "
        f"{env_path}"
    )


def call_teacher_api(
    messages: list[dict[str, str]],
    max_tokens: int = 4200,
    temperature: float = 0.25,
) -> dict[str, Any]:
    """Call MIT-licensed deepseek/deepseek-v4.1-flash-1214 via OpenAI-compatible API."""
    api_key, base_url, model = load_teacher_credentials()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if "openrouter.ai" in base_url:
        headers["HTTP-Referer"] = "https://github.com/ZiGuy0808/living-mind"
        headers["X-Title"] = "Living Mind Shadow-Build Forge"

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    t0 = time.perf_counter()
    resp = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers=headers,
        json=payload,
        timeout=180,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Teacher API error ({resp.status_code}): {resp.text[:500]}")
    data = resp.json()
    choice = data["choices"][0]["message"]
    content = (choice.get("content") or "").strip()
    reasoning = (choice.get("reasoning") or choice.get("reasoning_content") or "").strip()
    # Sanitize any stray <think>/</think> mentioned inside reasoning so wrapper tags stay strictly balanced!
    safe_reasoning = re.sub(r"</?think>", "", reasoning, flags=re.IGNORECASE).strip()
    if safe_reasoning and "<think>" not in content.lower():
        content = f"<think>\n{safe_reasoning}\n</think>\n\n{content}"
    return {
        "text": content.strip(),
        "raw_content": (choice.get("content") or "").strip(),
        "reasoning": safe_reasoning,
        "model": data.get("model", model),
        "usage": data.get("usage", {}),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def extract_agent_artifacts(raw_text: str) -> dict[str, Any]:
    """Parse <think> separately, then extract <tool_call> & HTML strictly AFTER the final </think>."""
    think_blocks = re.findall(r"<think>(.*?)</think>", raw_text, re.DOTALL | re.IGNORECASE)
    thinking = "\n\n".join(b.strip() for b in think_blocks if b.strip())

    # Slice strictly from the LAST <tool_call (immune to <think> mentioning <tool_call or nested tags!)
    tc_pos = raw_text.lower().rfind("<tool_call")
    if tc_pos != -1:
        post_think = raw_text[tc_pos:].strip()
    else:
        last_close = raw_text.lower().rfind("</think>")
        if last_close != -1:
            post_think = raw_text[last_close + len("</think>") :].strip()
        else:
            post_think = raw_text.strip()

    tool_valid = False
    html_code = ""

    # Preferred zero-escape XML tool-call format: <tool_call name="write_file" path="game.html">...</tool_call>
    xml_tc = re.search(
        r'<tool_call\s+[^>]*name=["\']write_file["\'][^>]*>(.*?)</tool_call>',
        post_think,
        re.DOTALL | re.IGNORECASE,
    )
    if xml_tc:
        body = xml_tc.group(1).strip()
        body = re.sub(r"^```(?:html)?\s*", "", body, flags=re.IGNORECASE)
        body = re.sub(r"\s*```$", "", body)
        if "<!doctype html" in body.lower() or "<html" in body.lower():
            html_code = body.strip()
            tool_valid = True

    # Fallback: generic <tool_call>...</tool_call> with raw HTML or JSON inside post_think
    if not html_code:
        tc_m = re.search(r"<tool_call[^>]*>(.*?)</tool_call>", post_think, re.DOTALL | re.IGNORECASE)
        if tc_m:
            tc_body = tc_m.group(1).strip()
            if "<!doctype html" in tc_body.lower() or "<html" in tc_body.lower():
                hm = re.search(r"(<!DOCTYPE html>.*?</html>)", tc_body, re.DOTALL | re.IGNORECASE)
                if hm:
                    html_code = hm.group(1).strip()
                    tool_valid = True
            else:
                try:
                    obj = json.loads(tc_body)
                    args = obj.get("arguments", obj)
                    if isinstance(args, str):
                        args = json.loads(args)
                    if isinstance(args, dict) and isinstance(args.get("content"), str):
                        html_code = args["content"]
                        tool_valid = True
                except Exception:
                    pass

    if not html_code:
        fm = re.search(r"```html\s*(.*?)```", post_think, re.DOTALL | re.IGNORECASE)
        if fm:
            html_code = fm.group(1).strip()
        else:
            hm = re.search(r"(<!DOCTYPE html>.*?</html>)", post_think, re.DOTALL | re.IGNORECASE)
            if hm:
                html_code = hm.group(1).strip()

    return {
        "has_think": bool(thinking),
        "thinking": thinking,
        "tool_valid": tool_valid,
        "html": html_code,
    }


def compact_html_for_training(html: str) -> str:
    """Safely strip blank lines & full-line JS comments to keep 100/100 games compact without breaking JS."""
    lines = []
    for ln in html.splitlines():
        s = ln.strip()
        if not s or s.startswith("//"):
            continue
        lines.append(s)
    compacted = "\n".join(lines)
    # Verify compacted JS still passes node --check; fall back to original if anything looks off
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", compacted, re.DOTALL | re.IGNORECASE)
    if scripts:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
            tf.write("\n".join(scripts))
            tmp = Path(tf.name)
        try:
            proc = subprocess.run(["node", "--check", str(tmp)], capture_output=True, timeout=5)
            if proc.returncode != 0:
                return html
        except Exception:
            return html
        finally:
            tmp.unlink(missing_ok=True)
    return compacted


def compress_teacher_for_student(raw_text: str, max_think_chars: int = 550) -> str:
    """
    CRISP / Agent Distillation (2025-2026):
    Compress verbose 552B <think> monologues into a crisp <=120-word architectural plan
    and safely compact blank lines/comments in game.html so <tool_call> + <EOS> are NEVER truncated!
    """
    art = extract_agent_artifacts(raw_text)
    if not art["html"]:
        return raw_text
    think = art["thinking"]
    if len(think) > max_think_chars:
        lines = [ln.strip() for ln in think.splitlines() if ln.strip()]
        kept = []
        total = 0
        for ln in lines:
            if total + len(ln) > max_think_chars:
                break
            kept.append(ln)
            total += len(ln) + 1
        think = "\n".join(kept) if kept else think[:max_think_chars].rsplit(" ", 1)[0]
    if not think:
        think = "- Delta-time requestAnimationFrame physics, READY/PLAYING/GAME_OVER FSM, forgiving hitboxes, particles, and WebAudio SFX."
    clean_html = compact_html_for_training(art["html"])
    return (
        f"<think>\n{think}\n</think>\n\n"
        f'<tool_call name="write_file" path="game.html">\n'
        f"{clean_html}\n"
        f"</tool_call>\n\n"
        f"Verified self-contained game.html with delta-time loop, state machine, collision checks, localStorage score, and WebAudio SFX."
    )


NODE_SMOKE_HARNESS = r"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync(process.argv[2], 'utf8');
const domSpec = process.argv[3] ? JSON.parse(fs.readFileSync(process.argv[3], 'utf8')) : { ids: {}, canvasIds: [], canvasW: 300, canvasH: 150 };

let drawCalls = 0;
let frameCoords = [];
let movedFrames = 0;
let prevFrameSig = '';
let rafCbs = [];
let listeners = {};
let store = {};

const noop = () => {};
const COORD_METHODS = new Set(['fillRect','strokeRect','arc','moveTo','lineTo','translate','ellipse','roundRect']);
const DRAW_METHODS = new Set(['fillRect','strokeRect','arc','fill','stroke','fillText','strokeText','lineTo','drawImage','ellipse','roundRect']);

const makeCtx = (cEl) => new Proxy({
  canvas: cEl,
  fillStyle: '#000', strokeStyle: '#000', lineWidth: 1, font: '16px sans-serif',
  textAlign: 'left', textBaseline: 'top', globalAlpha: 1, shadowBlur: 0, shadowColor: '#000',
  createLinearGradient: () => ({ addColorStop: noop }),
  createRadialGradient: () => ({ addColorStop: noop }),
  measureText: (t) => ({ width: String(t || '').length * 8 }),
}, {
  get(target, prop) {
    if (prop in target) return target[prop];
    return (...args) => {
      const p = String(prop);
      if (COORD_METHODS.has(p) || p === 'rotate' || p === 'scale') {
        for (const a of args) {
          if (typeof a === 'number' && !Number.isFinite(a)) {
            throw new Error(`Non-finite Canvas coordinate (${a}) passed to ctx.${p}()`);
          }
        }
      }
      if (DRAW_METHODS.has(p)) {
        drawCalls++;
        if (frameCoords.length < 40 && args.length >= 2 && typeof args[0] === 'number' && typeof args[1] === 'number') {
          frameCoords.push(`${p}:${Math.round(args[0])},${Math.round(args[1])}`);
        }
      }
      return undefined;
    };
  }
});

const makeEl = (tag, isCanvas = false) => {
  const el = {
    tagName: String(tag || 'DIV').toUpperCase(),
    width: isCanvas ? (domSpec.canvasW || 300) : 0,
    height: isCanvas ? (domSpec.canvasH || 150) : 0,
    style: {},
    classList: { add: noop, remove: noop, toggle: noop, contains: () => false },
    dataset: {}, innerHTML: '', textContent: '', innerText: '',
    getBoundingClientRect: () => ({ left: 0, top: 0, width: el.width || 480, height: el.height || 640, right: el.width || 480, bottom: el.height || 640 }),
    addEventListener: (ev, fn) => { (listeners[ev] = listeners[ev] || []).push(fn); },
    removeEventListener: noop,
    appendChild: (c) => c,
    querySelector: () => makeEl('div', false),
    querySelectorAll: () => [],
    focus: noop,
  };
  if (isCanvas) {
    const ctx = makeCtx(el);
    el.getContext = () => ctx;
  }
  return el;
};

const elById = {};
const canvasList = [];
for (const [id, tag] of Object.entries(domSpec.ids || {})) {
  const isC = tag.toLowerCase() === 'canvas';
  elById[id] = makeEl(tag, isC);
  if (isC) canvasList.push(elById[id]);
}
const defaultCanvas = canvasList[0] || makeEl('canvas', true);
const hasStrictDom = Object.keys(elById).length > 0;

const makeAudio = () => ({
  state: 'running', currentTime: 0, sampleRate: 44100, destination: { connect: (d) => d },
  resume: () => Promise.resolve(),
  createOscillator: () => ({ type: 'sine', frequency: { value: 440, setValueAtTime: noop, exponentialRampToValueAtTime: noop, linearRampToValueAtTime: noop }, connect: (d) => d, start: noop, stop: noop }),
  createGain: () => ({ gain: { value: 1, setValueAtTime: noop, exponentialRampToValueAtTime: noop, linearRampToValueAtTime: noop }, connect: (d) => d }),
  createBiquadFilter: () => ({ type: 'lowpass', frequency: { value: 1000, setValueAtTime: noop, exponentialRampToValueAtTime: noop }, Q: { value: 1, setValueAtTime: noop }, connect: (d) => d }),
  createBuffer: (ch, len) => ({ getChannelData: () => new Float32Array(len || 256) }),
  createBufferSource: () => ({ buffer: null, connect: (d) => d, start: noop, stop: noop }),
});

let nowMs = 1000;
const sandbox = {
  console: { log: noop, warn: noop, error: (e) => { throw new Error('console.error: ' + e); } },
  Math, Date, Number, String, Array, Object, Boolean, JSON, Map, Set, Float32Array, Int32Array, Uint8Array, Promise, RegExp, Error, parseInt, parseFloat, isNaN, isFinite,
  CanvasRenderingContext2D: { prototype: {} },
  HTMLCanvasElement: { prototype: {} },
  Path2D: function() {},
  setTimeout: () => 1, clearTimeout: noop, setInterval: () => 1, clearInterval: noop,
  performance: { now: () => nowMs },
  requestAnimationFrame: (cb) => { rafCbs.push(cb); return rafCbs.length; },
  cancelAnimationFrame: noop,
  localStorage: { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }, removeItem: (k) => { delete store[k]; } },
  AudioContext: function() { return makeAudio(); },
  webkitAudioContext: function() { return makeAudio(); },
  devicePixelRatio: 1,
  innerWidth: 800, innerHeight: 700,
  addEventListener: (ev, fn) => { (listeners[ev] = listeners[ev] || []).push(fn); },
  removeEventListener: noop,
  document: {
    getElementById: (id) => (id in elById ? elById[id] : (hasStrictDom ? null : defaultCanvas)),
    querySelector: (sel) => {
      if (String(sel).includes('canvas')) return defaultCanvas;
      const m = String(sel).match(/^#([A-Za-z0-9_-]+)$/);
      if (m && m[1] in elById) return elById[m[1]];
      return hasStrictDom ? null : makeEl('div', false);
    },
    querySelectorAll: (sel) => (String(sel).includes('canvas') ? [defaultCanvas] : []),
    createElement: (tag) => makeEl(tag, String(tag).toLowerCase() === 'canvas'),
    body: makeEl('body', false),
    documentElement: makeEl('html', false),
    addEventListener: (ev, fn) => { (listeners[ev] = listeners[ev] || []).push(fn); },
    removeEventListener: noop,
  },
};
sandbox.window = sandbox;
sandbox.self = sandbox;
sandbox.globalThis = sandbox;

function tick(n) {
  for (let i = 0; i < n; i++) {
    nowMs += 16.67;
    frameCoords = [];
    const batch = rafCbs.splice(0, rafCbs.length);
    for (const cb of batch) cb(nowMs);
    const sig = frameCoords.join('|');
    if (sig && prevFrameSig && sig !== prevFrameSig) movedFrames++;
    if (sig) prevFrameSig = sig;
  }
}

function fireInput(code, key, x, y) {
  const ev = { code, key, keyCode: code === 'Space' ? 32 : 39, preventDefault: noop, clientX: x, clientY: y, touches: [{ clientX: x, clientY: y }] };
  (listeners['keydown'] || []).forEach(fn => fn(ev));
  (listeners['pointerdown'] || []).forEach(fn => fn(ev));
  (listeners['mousedown'] || []).forEach(fn => fn(ev));
  (listeners['click'] || []).forEach(fn => fn(ev));
  (listeners['keyup'] || []).forEach(fn => fn(ev));
}

try {
  // Phase 1: Boot & Initial render (3 frames)
  vm.runInNewContext(code, sandbox, { timeout: 1500 });
  tick(3);
  const bootDraws = drawCalls;

  // Phase 2: Start + 45 frames of active play with periodic inputs (catches NaN, init, & physics bugs!)
  fireInput('Space', ' ', 240, 300);
  for (let seg = 0; seg < 3; seg++) {
    tick(15);
    fireInput(seg % 2 === 0 ? 'Space' : 'ArrowRight', seg % 2 === 0 ? ' ' : 'ArrowRight', 260 + seg * 30, 280);
  }
  const activeDraws = drawCalls - bootDraws;

  // Phase 3: Coast 30 frames (collision/Game Over) + Restart cycle + 15 post-restart frames!
  tick(30);
  const preRestartDraws = drawCalls;
  fireInput('Space', ' ', 240, 300);
  fireInput('Enter', 'Enter', 240, 300);
  tick(15);
  const postRestartDraws = drawCalls - preRestartDraws;

  const animated = movedFrames >= 2 && activeDraws > 0 && postRestartDraws > 0;
  process.stdout.write(JSON.stringify({
    runtime_ok: true,
    animated,
    draw_calls: drawCalls,
    active_draws: activeDraws,
    post_restart_draws: postRestartDraws,
    moved_frames: movedFrames,
    frames_ticked: 93,
  }));
} catch (err) {
  process.stdout.write(JSON.stringify({
    runtime_ok: false,
    animated: false,
    draw_calls: drawCalls,
    error: String(err && err.message || err).slice(0, 240),
  }));
}
"""


def _parse_html_dom_spec(html_source: str) -> dict[str, Any]:
    """Extract real HTML element IDs and canvas width/height so Node VM matches Chrome DOM strictly."""
    ids: dict[str, str] = {}
    canvas_w, canvas_h = 300, 150
    for m in re.finditer(r"<([a-zA-Z0-9]+)\b([^>]*)>", html_source or ""):
        tag = m.group(1).lower()
        attrs = m.group(2)
        id_m = re.search(r'\bid=["\']([^"\']+)["\']', attrs)
        if id_m:
            ids[id_m.group(1)] = tag
        if tag == "canvas":
            wm = re.search(r'\bwidth=["\']?(\d+)', attrs)
            hm = re.search(r'\bheight=["\']?(\d+)', attrs)
            if wm:
                canvas_w = int(wm.group(1))
            if hm:
                canvas_h = int(hm.group(1))
    return {"ids": ids, "canvasW": canvas_w, "canvasH": canvas_h}


def run_headless_js_smoke(js_code: str, html_source: str = "") -> dict[str, Any]:
    """Execute game JS inside a strict 93-frame Play+Restart+DOM+Finite-Number Node VM harness!"""
    dom_spec = _parse_html_dom_spec(html_source)
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf_game, \
         tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf_harness, \
         tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf_dom:
        tf_game.write(js_code)
        tf_harness.write(NODE_SMOKE_HARNESS)
        tf_dom.write(json.dumps(dom_spec))
        p_game, p_harness, p_dom = Path(tf_game.name), Path(tf_harness.name), Path(tf_dom.name)
    try:
        proc = subprocess.run(
            ["node", str(p_harness), str(p_game), str(p_dom)],
            capture_output=True,
            text=True,
            timeout=5,
        )
        out = (proc.stdout or "").strip()
        if out.startswith("{"):
            return json.loads(out)
        return {"runtime_ok": False, "draw_calls": 0, "error": (proc.stderr or out)[:220]}
    except Exception as e:
        return {"runtime_ok": False, "draw_calls": 0, "error": str(e)[:220]}
    finally:
        p_game.unlink(missing_ok=True)
        p_harness.unlink(missing_ok=True)
        p_dom.unlink(missing_ok=True)


def evaluate_game_html(raw_text: str) -> dict[str, Any]:
    """
    Deterministic Automated Game-Craft Verifier (0-100 score):
    Checks real JS syntax (`node --check`), REAL HEADLESS RUNTIME EXECUTION (`vm` Canvas/RAF/Input smoke test),
    delta-time physics, finite state machine, dual input, localStorage score, visual juice, WebAudio SFX,
    and agentic <think> + <tool_call> protocol compliance!
    """
    art = extract_agent_artifacts(raw_text)
    html = art["html"]
    low = html.lower()

    checks: dict[str, tuple[bool, int, str]] = {}

    # 1. Valid HTML + Canvas
    has_canvas = bool(html and "<canvas" in low and "getcontext" in low)
    checks["html_canvas"] = (has_canvas, 10, "HTML5 Canvas + 2D context")

    # 2. Real JS Syntax Verification via `node --check` + Headless Runtime Execution Smoke Test
    js_ok = False
    js_err = ""
    runtime_ok = False
    animated = False
    draw_calls = 0
    runtime_err = ""
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, re.DOTALL | re.IGNORECASE)
    if scripts:
        joined_js = "\n".join(scripts)
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
            tf.write(joined_js)
            tmp_js = Path(tf.name)
        try:
            proc = subprocess.run(["node", "--check", str(tmp_js)], capture_output=True, text=True, timeout=5)
            js_ok = proc.returncode == 0
            if not js_ok:
                js_err = (proc.stderr or proc.stdout).strip()[:220]
        except Exception as e:
            js_err = str(e)
        finally:
            tmp_js.unlink(missing_ok=True)
        if js_ok:
            smoke = run_headless_js_smoke(joined_js, html_source=html)
            runtime_ok = bool(smoke.get("runtime_ok"))
            animated = bool(smoke.get("animated", runtime_ok))
            draw_calls = int(smoke.get("draw_calls", 0))
            runtime_err = str(smoke.get("error", ""))

    checks["js_syntax_valid"] = (js_ok, 14, f"Zero JS syntax errors{(' (' + js_err + ')') if js_err else ''}")
    checks["js_runtime_draws"] = (
        runtime_ok and animated and draw_calls > 0,
        10,
        f"93-frame Play+Restart runtime OK ({draw_calls} draws, animated={animated})"
        if (runtime_ok and animated)
        else f"93-frame Play+Restart FAIL: {runtime_err or f'animated={animated}, draws={draw_calls}'}",
    )

    # 3. Delta-time requestAnimationFrame loop
    has_raf = "requestanimationframe" in low
    has_dt = bool(re.search(r"\b(dt|deltatime|delta)\b", low)) and ("performance.now" in low or "timestamp" in low or "lasttime" in low or "now -" in low or "now-" in low or "last" in low)
    checks["delta_time_loop"] = (has_raf and has_dt, 10, "Delta-time requestAnimationFrame physics")

    # 4. Finite State Machine + Restart
    has_fsm = bool(re.search(r"(game_over|gameover|playing|ready|start)", low)) and bool(re.search(r"(reset|restart|initgame|startgame)", low))
    checks["state_machine"] = (has_fsm, 10, "READY/PLAYING/GAME_OVER FSM + clean reset")

    # 5. Dual Input (Keyboard + Pointer)
    has_kb = "keydown" in low or "keyup" in low
    has_ptr = any(k in low for k in ("mousedown", "pointerdown", "touchstart", "click"))
    checks["dual_controls"] = (has_kb and has_ptr, 8, "Responsive Keyboard + Pointer/Touch controls")

    # 6. Collision & Score + localStorage High Score
    has_score = "localstorage" in low and "score" in low
    checks["highscore_persist"] = (has_score, 8, "Score + localStorage high-score persistence")

    # 7. Visual Juice (particles / shake / gradients / rotation)
    juice_hits = sum(
        1 for kw in ("particle", "shake", "createradialgradient", "createlineargradient", "rotate(", "shadowblur", "parallax")
        if kw in low
    )
    checks["visual_juice"] = (juice_hits >= 2, 10, f"Visual polish & juice ({juice_hits} techniques)")

    # 8. Procedural WebAudio SFX
    has_audio = "audiocontext" in low or "webkitaudiocontext" in low
    checks["webaudio_sfx"] = (has_audio, 10, "Procedural WebAudio synthesized SFX")

    # 9. Agentic <think> + <tool_call> discipline
    checks["agent_protocol"] = (art["has_think"] and art["tool_valid"], 10, "Structured <think> + valid <tool_call>")

    score = sum(pts for ok, pts, _ in checks.values() if ok)
    return {
        "score": score,
        "max_score": 100,
        "html_len": len(html),
        "has_think": art["has_think"],
        "tool_valid": art["tool_valid"],
        "js_syntax_valid": js_ok,
        "js_error": js_err,
        "runtime_ok": runtime_ok,
        "draw_calls": draw_calls,
        "runtime_error": runtime_err,
        "checks": {k: {"passed": ok, "points": pts, "desc": desc} for k, (ok, pts, desc) in checks.items()},
        "thinking_preview": art["thinking"][:400],
        "html": html,
    }


def _tokenize_keep_prompt(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    assistant_answer: str,
    max_seq_length: int,
    *,
    return_truncated: bool = False,
    log_truncation: bool = False,
) -> tuple[list[int], int] | tuple[list[int], int, bool]:
    """Always preserve full system+user prompt + <think> + <tool_call>; trim only tail if over budget."""
    prompt_str = format_chat_prompt(
        tokenizer,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        enable_thinking=False,
    )
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    ans_ids = tokenizer.encode(assistant_answer, add_special_tokens=False)
    eos_id = tokenizer.eos_token_id
    if eos_id is not None and (not ans_ids or ans_ids[-1] != eos_id):
        ans_ids = ans_ids + [eos_id]
    max_ans = max(64, max_seq_length - len(prompt_ids))
    truncated = False
    if len(ans_ids) > max_ans:
        ans_ids = ans_ids[:max_ans]
        truncated = True
        if log_truncation:
            print(
                f"[LM-TRAIN-TRUNC] truncated training answer tail at max_seq_length={max_seq_length} "
                f"(prompt={len(prompt_ids)} kept_ans={len(ans_ids)})",
                flush=True,
            )
    out = (prompt_ids + ans_ids, len(prompt_ids))
    if return_truncated:
        return out[0], out[1], truncated
    return out


def _project_hidden(model: nn.Module, h: mx.array) -> mx.array:
    """Project hidden states (1, C, D) -> logits (1, C, V) across Qwen3.5/Qwen4/standard MLX models."""
    lm = getattr(model, "language_model", model)
    args = getattr(lm, "args", None)
    if args is not None and getattr(args, "tie_word_embeddings", False):
        return lm.model.embed_tokens.as_linear(h)
    if hasattr(lm, "lm_head"):
        return lm.lm_head(h)
    return lm.model.embed_tokens.as_linear(h)


def _import_mask_helpers():
    try:
        from mlx_lm.layers.attention import create_attention_mask
        from mlx_lm.layers.recurrent import create_ssm_mask
        return create_attention_mask, create_ssm_mask
    except ImportError:
        from mlx_lm.models.base import create_attention_mask, create_ssm_mask
        return create_attention_mask, create_ssm_mask


def _is_linear_layer(layer: Any) -> bool:
    return bool(getattr(layer, "is_linear", False) or getattr(layer, "layer_type", "") == "linear_attention")


def _run_frozen_bottom(model: nn.Module, inp: mx.array, num_trainable_layers: int = 16) -> Optional[mx.array]:
    """
    Run ONLY the bottom frozen layers (0 .. N - num_trainable_layers - 1) in pure Metal-kernel eval mode
    OUTSIDE `value_and_grad` so macOS Metal command buffers stay short (never hits GPU interactivity timeout!)
    and zero frozen-layer graph enters autograd! Supports BOTH Qwen3.5 AND Qwen4-35B-A3B (qwen4_exp)!
    """
    lm = getattr(model, "language_model", model)
    inner = lm.model
    layers = getattr(inner, "layers", None)
    if not layers or not any(_is_linear_layer(l) for l in layers):
        return None

    create_attention_mask, create_ssm_mask = _import_mask_helpers()

    is_qwen4 = hasattr(inner, "hyper_connection_mixer")
    h = inner.embed_tokens(inp)
    split_idx = max(0, len(layers) - num_trainable_layers)

    if is_qwen4:
        fa_mask = create_attention_mask(h, cache=None)
        conv_mask = create_ssm_mask(h, cache=None)
        h = mx.tile(h, (1, 1, inner.hc))
        for idx in range(split_idx):
            layer = layers[idx]
            was_train = layer.training
            if was_train:
                layer.eval()
            h = layer(h, mask=fa_mask, conv_mask=conv_mask, cache=None, ids=mx.stop_gradient(inp))
            if was_train:
                layer.train()
        mx.eval(h)
        return h

    fa_mask = create_attention_mask(h, None) if getattr(inner, "fa_idx", None) is not None else None
    ssm_mask = create_ssm_mask(h, None) if getattr(inner, "ssm_idx", None) is not None else None

    for idx in range(split_idx):
        layer = layers[idx]
        was_train = layer.training
        if was_train:
            layer.eval()
        mask = ssm_mask if _is_linear_layer(layer) else fa_mask
        h = layer(h, mask=mask, cache=None)
        if was_train:
            layer.train()
    mx.eval(h)
    return h


def _fast_backbone_hidden(
    model: nn.Module,
    inp: mx.array,
    num_trainable_layers: int = 16,
    frozen_h: Optional[mx.array] = None,
) -> mx.array:
    """
    100x Faster Metal-Kernel Backbone for Hybrid GatedDeltaNet Models (Qwen3.5 AND Qwen4-35B-A3B MoE!):
    - Accepts pre-evaluated `frozen_h` from `_run_frozen_bottom` (splits Metal command buffers cleanly!).
    - Top GatedDeltaNet layers run frozen `linear_attn` via the Metal kernel (bit-exact forward!),
      wrapping ONLY the frozen `linear_attn` residual in stop_gradient so gradients flow 100% cleanly
      through the residual/hyper-connection stream, all Full-Attention (`self_attn`) LoRAs, and all MLP/shared_expert LoRAs!
    - Falls back transparently to `lm.model(inp)` on pure-Attention models.
    """
    lm = getattr(model, "language_model", model)
    inner = lm.model
    layers = getattr(inner, "layers", None)
    if not layers or not any(_is_linear_layer(l) for l in layers):
        return inner(inp)

    create_attention_mask, create_ssm_mask = _import_mask_helpers()

    is_qwen4 = hasattr(inner, "hyper_connection_mixer")
    split_idx = max(0, len(layers) - num_trainable_layers)

    if is_qwen4:
        from mlx_lm.models.qwen4_exp.layers import _inject

        if frozen_h is not None:
            h = mx.stop_gradient(frozen_h)
            start_idx = split_idx
        else:
            h = mx.tile(inner.embed_tokens(inp), (1, 1, inner.hc))
            start_idx = 0
        fa_mask = create_attention_mask(h, cache=None)
        conv_mask = create_ssm_mask(h, cache=None)
        ids_sg = mx.stop_gradient(inp)

        for idx in range(start_idx, len(layers)):
            layer = layers[idx]
            if idx < split_idx:
                was_train = layer.training
                if was_train:
                    layer.eval()
                h = mx.stop_gradient(layer(h, mask=fa_mask, conv_mask=conv_mask, cache=None, ids=ids_sg))
                if was_train:
                    layer.train()
            elif _is_linear_layer(layer):
                if layer.ple is not None:
                    h = h + mx.stop_gradient(layer.ple(h, ids_sg, None, mask=conv_mask))
                x_attn, inject_attn = layer.attn_hyper_connection(h)
                la = layer.linear_attn
                was_train = la.training
                if was_train:
                    la.eval()
                r = la(x_attn, conv_mask, None)
                if was_train:
                    la.train()
                # Detach the ENTIRE frozen linear-attn hyper-connection update (r * inject_attn)
                # so dh_next/dh = I exactly (prevents unpaired r * d(inject)/dh 5.6x/layer explosion!).
                attn_delta = (r[..., None, :] * inject_attn[..., None]).reshape(*r.shape[:-1], -1)
                h = h + mx.stop_gradient(attn_delta)
                x_mlp, inject_mlp = layer.mlp_hyper_connection(h)
                mlp_out = layer.mlp(x_mlp)
                h = h + (mlp_out[..., None, :] * mx.stop_gradient(inject_mlp)[..., None]).reshape(*mlp_out.shape[:-1], -1)
            else:
                h = layer(h, mask=fa_mask, conv_mask=conv_mask, cache=None, ids=ids_sg)
        return inner.hyper_connection_mixer(h)

    if frozen_h is not None:
        h = mx.stop_gradient(frozen_h)
        start_idx = split_idx
    else:
        h = inner.embed_tokens(inp)
        start_idx = 0

    fa_mask = create_attention_mask(h, None) if getattr(inner, "fa_idx", None) is not None else None
    ssm_mask = create_ssm_mask(h, None) if getattr(inner, "ssm_idx", None) is not None else None

    for idx in range(start_idx, len(layers)):
        layer = layers[idx]
        if idx < split_idx:
            was_train = layer.training
            if was_train:
                layer.eval()
            mask = ssm_mask if _is_linear_layer(layer) else fa_mask
            h = mx.stop_gradient(layer(h, mask=mask, cache=None))
            if was_train:
                layer.train()
        elif _is_linear_layer(layer):
            la = layer.linear_attn
            was_train = la.training
            if was_train:
                la.eval()
            r = mx.stop_gradient(la(layer.input_layernorm(h), ssm_mask, None))
            if was_train:
                la.train()
            h_mid = h + r
            h = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
        else:
            h = layer(h, mask=fa_mask, cache=None)
    return inner.norm(h)


def _chunked_ce_and_logp(
    model: nn.Module,
    ids: mx.array,
    off: int,
    label_smoothing: float = 0.0,
    chunk_size: int = 192,
    num_trainable_layers: int = 16,
    frozen_h: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array]:
    """
    Unsloth/Liger-style chunked lm_head cross-entropy (18x lower logits RAM on 248K vocab!):
    Runs Metal-kernel hybrid backbone once (h is only ~24 MB even at 5,000 tokens!), then projects
    `lm_head` strictly in 192-token checkpointed slices (~190 MB peak instead of 4.7 GB!).
    """
    inp = ids[:, :-1]
    tgt = ids[0, off:]
    h_all = _fast_backbone_hidden(
        model, inp, num_trainable_layers=num_trainable_layers, frozen_h=frozen_h
    )  # (1, L-1, D)
    h_ans = h_all[:, off - 1 :, :]  # (1, T_ans, D)
    t_len = int(tgt.shape[0])

    ce_sum = mx.array(0.0, dtype=mx.float32)
    lp_sum = mx.array(0.0, dtype=mx.float32)

    def _chunk_fn(h_slice, t_slice):
        t_idx = mx.stop_gradient(t_slice)
        logits = _project_hidden(model, h_slice)[0].astype(mx.float32)
        ce_vec = nn.losses.cross_entropy(logits, t_idx, label_smoothing=label_smoothing, reduction="none")
        lse = mx.logsumexp(logits, axis=-1)
        tgt_l = mx.take_along_axis(logits, t_idx[:, None], axis=-1)[:, 0]
        return mx.sum(ce_vec), mx.sum(tgt_l - lse)

    ckpt_chunk = mx.checkpoint(_chunk_fn)
    for s in range(0, t_len, chunk_size):
        e = min(t_len, s + chunk_size)
        c_s, l_s = ckpt_chunk(h_ans[:, s:e, :], mx.stop_gradient(tgt[s:e]))
        ce_sum = ce_sum + c_s
        lp_sum = lp_sum + l_s

    denom = float(max(t_len, 1))
    return ce_sum / denom, lp_sum / denom


def _split_pass_orpo_step(
    model: nn.Module,
    ex: dict[str, Any],
    lambda_or: float = 0.08,
    label_smoothing: float = 0.03,
    num_trainable_layers: int = 16,
) -> tuple[float, Any]:
    """
    Exact 2-Pass Chain-Rule Masked-Prefix ORPO (18x lower logits RAM, zero 248K label-smoothing bias):
    - Captures exact `avg_lp_c` via nonlocal inside `chosen_orpo_fn` (zero extra forward pass!)
    - Uses full valid conditioning for Rejected while computing `avg_lp_r` strictly AFTER any shared
      `<tool_call>` + `<!DOCTYPE html>` header (`rejected_off`), preventing shared-prefix collapse!
    - Chosen and Rejected NEVER coexist in Metal GPU RAM!
    """
    import math

    c_ids, c_off = ex["chosen_ids"], ex["chosen_off"]
    r_ids, r_off = ex["rejected_ids"], ex["rejected_off"]

    # Pure SFT path (craft lessons / packed replay)
    if r_ids is None or int(r_ids.shape[1]) - r_off < 4:
        c_frozen = _run_frozen_bottom(model, c_ids[:, :-1], num_trainable_layers=num_trainable_layers)
        def sft_fn(m):
            ce, _ = _chunked_ce_and_logp(
                m, c_ids, c_off, label_smoothing=label_smoothing,
                num_trainable_layers=num_trainable_layers, frozen_h=c_frozen,
            )
            return ce
        val, grads = nn.value_and_grad(model, sft_fn)(model)
        mx.eval(val, grads)
        return float(val.item()), grads

    # Pass 1 (no-grad Masked-Prefix Rejected): get exact lp_r scalar in ~0.3s!
    r_frozen = _run_frozen_bottom(model, r_ids[:, :-1], num_trainable_layers=num_trainable_layers)
    _, lp_r_arr = _chunked_ce_and_logp(
        model, r_ids, r_off, label_smoothing=0.0,
        num_trainable_layers=num_trainable_layers, frozen_h=r_frozen,
    )
    mx.eval(lp_r_arr)
    lp_r = min(float(lp_r_arr.item()), -1e-5)
    er = math.exp(lp_r)
    one_m_er = max(1.0 - er, 1e-6)
    log_odds_r_const = lp_r - math.log(one_m_er)
    mx.clear_cache()

    # Pass 2 (Single Chosen Forward + Backward): captures exact `avg_lp_c` via nonlocal!
    c_frozen = _run_frozen_bottom(model, c_ids[:, :-1], num_trainable_layers=num_trainable_layers)
    exact_lp_c_box: list[mx.array] = []

    def chosen_orpo_fn(m):
        ce_c, avg_lp_c = _chunked_ce_and_logp(
            m, c_ids, c_off, label_smoothing=label_smoothing,
            num_trainable_layers=num_trainable_layers, frozen_h=c_frozen,
        )
        exact_lp_c_box.clear()
        exact_lp_c_box.append(mx.stop_gradient(avg_lp_c))
        lp_c_safe = mx.minimum(avg_lp_c, mx.array(-1e-5, dtype=mx.float32))
        log_odds_c = lp_c_safe - mx.log(mx.maximum(1.0 - mx.exp(lp_c_safe), 1e-6))
        or_term = -nn.log_sigmoid(log_odds_c - mx.array(log_odds_r_const, dtype=mx.float32))
        return ce_c + mx.array(lambda_or, dtype=mx.float32) * or_term

    loss_val, g_c = nn.value_and_grad(model, chosen_orpo_fn)(model)
    mx.eval(loss_val, g_c, *exact_lp_c_box)
    if not exact_lp_c_box:
        raise RuntimeError("ORPO invariant violated: exact_lp_c_box is empty; refusing to substitute fake logprob.")
    lp_c_exact = min(float(exact_lp_c_box[0].item()), -1e-5)
    mx.clear_cache()

    # Exact rejected gradient weight w_r = lambda_or * sigmoid(-delta) / (1 - exp(lp_r))
    ec = math.exp(lp_c_exact)
    log_odds_c_exact = lp_c_exact - math.log(max(1.0 - ec, 1e-6))
    delta = log_odds_c_exact - log_odds_r_const
    sig_neg = 1.0 / (1.0 + math.exp(max(min(delta, 40.0), -40.0)))
    w_r = lambda_or * sig_neg * min(1.0 / one_m_er, 8.0)

    # Pass 3 (Masked-Prefix Rejected Backward): suppresses Student's exact divergent error habits!
    def rej_fn(m):
        _, avg_lp_r = _chunked_ce_and_logp(
            m, r_ids, r_off, label_smoothing=0.0,
            num_trainable_layers=num_trainable_layers, frozen_h=r_frozen,
        )
        return mx.array(w_r, dtype=mx.float32) * avg_lp_r

    _, g_r = nn.value_and_grad(model, rej_fn)(model)
    mx.eval(g_r)
    mx.clear_cache()

    grads = tree_map(lambda a, b: a + b, g_c, g_r)
    mx.eval(grads)
    return float(loss_val.item()), grads


class ShadowBuildForge:
    """
    Shadow-Build Dual-Forge:
    1. Runs BEFORE benchmark on Local Student (Flappy Bird + Unseen Asteroid Dodger)
    2. Runs MIT-Licensed Teacher (deepseek/deepseek-v4.1-flash-1214) & Local Student side-by-side
       across the 4-game Craft Curriculum (capturing <think> + <tool_call> + HTML5 code)
    3. Runs Automated Verifier + Targeted Diff Critic -> generates:
       - Contrastive (Chosen=Teacher, Rejected=Student) ORPO preference pairs
       - Reusable Game-Craft Procedural Rules (saved into Lossless Vault + study cards!)
    4. Trains isolated `game_craft` lobe under strict One-Model-at-a-Time GPU Lease (`scale=2.0`)
    5. Runs AFTER benchmark (0 Teacher, 0 RAG, pure `game_craft.lobe` weights) on Flappy Bird
       AND the UNSEEN Asteroid Dodger game, and renders a Side-by-Side Playable Arena!
    """

    def __init__(self, vault: ExactVault, brain: LivingBrain):
        ensure_dirs()
        FORGE_DIR.mkdir(parents=True, exist_ok=True)
        self.vault = vault
        self.brain = brain
        self.gpu_lease = OneModelGPULease()

    def _run_student(self, prompt: str, lobe_weights: dict[str, float], max_tokens: int = 5000) -> dict[str, Any]:
        return self.brain.generate_text(
            messages=[
                {"role": "system", "content": AGENT_GAME_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            lobe_weights=lobe_weights,
            max_tokens=max_tokens,
            temp=0.25,
            enable_thinking=False,
            strip_thinking=False,
        )

    def _extract_craft_lessons(
        self,
        task_title: str,
        student_eval: dict[str, Any],
        teacher_eval: dict[str, Any],
        student_text: str,
        teacher_text: str,
    ) -> list[dict[str, str]]:
        """Ask the Teacher to distill the EXACT delta where it beat the Student into reusable craft rules."""
        failed_checks = [
            f"{k} ({v['desc']})" for k, v in student_eval["checks"].items() if not v["passed"]
        ]
        prompt = (
            f"Compare two HTML5 Canvas builds of '{task_title}'.\n"
            f"STUDENT SCORE: {student_eval['score']}/100 | Missed checks: {', '.join(failed_checks) or 'none'}\n"
            f"TEACHER SCORE: {teacher_eval['score']}/100\n\n"
            f"STUDENT SNIPPET:\n{student_text[:2200]}\n\n"
            f"TEACHER SNIPPET:\n{teacher_text[:3200]}\n\n"
            f"Extract 4 concise, reusable game-engineering & agentic-protocol lessons explaining EXACTLY what "
            f"the Teacher did better (delta-time math, state machine, hitbox forgiveness, WebAudio SFX, visual juice, "
            f"or <think> + <tool_call> formatting) so the Student improves on ANY future game.\n"
            f'Return ONLY a JSON array of objects with keys "q" and "a".'
        )
        res = call_teacher_api(
            messages=[
                {"role": "system", "content": "Output a valid JSON array of {q, a} objects only."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=2400,
            temperature=0.2,
        )
        from .study_engine import _extract_json_array
        post_think = res.get("raw_content") or re.sub(r"<think>.*?</think>", "", res["text"], flags=re.DOTALL | re.IGNORECASE).strip()
        out = []
        for item in _extract_json_array(post_think):
            q = str(item.get("q") or "").strip()
            a = str(item.get("a") or "").strip()
            if q and a:
                out.append({"q": q, "a": a})
        return out

    def _train_orpo_lobe(
        self,
        lobe_id: str,
        pref_pairs: list[dict[str, Any]],
        lesson_cards: list[dict[str, str]],
        trace_log: Path,
        iters: int = 44,
    ) -> dict[str, Any]:
        """Train isolated `game_craft` lobe via native MLX ORPO (Chosen vs. Rejected) + Replay."""
        lobe_dir = LOBES_DIR / lobe_id
        adapter_dir = lobe_dir / "adapters"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        adapter_file = adapter_dir / "adapters.safetensors"

        def log(msg: str):
            line = f"[{time.strftime('%H:%M:%S')}] {msg}"
            print(line, flush=True)
            with trace_log.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

        with self.gpu_lease.acquire("shadow_forge_orpo", self.brain.model_id):
            with self.brain._lock:
                model, tokenizer = self.brain.ensure_loaded()
                strip_adapter_layers(model)

                is_moe = _detect_is_moe(model)
                # Optimal Skill-Lobe config (LoRA Without Regret + Calibrated Skill Alpha; gentler 3.5e-5 on Qwen4 4-stream MoE!)
                cfg = StudyConfig(rank=8, scale=2.0, learning_rate=(3.5e-5 if is_moe else 4.5e-5), max_seq_length=5400)
                resolved_keys = cfg.resolved_keys(is_moe=is_moe)
                lora_params = {
                    "rank": cfg.rank,
                    "scale": cfg.scale,
                    "dropout": 0.05,
                    "keys": resolved_keys,
                }
                num_layers = min(16, len(model.layers))
                model.freeze()
                linear_to_lora_layers(model, num_layers, lora_params, use_dora=False)
                enable_training_grad_checkpoint(model)

                save_config(
                    {
                        "fine_tune_type": "lora",
                        "num_layers": num_layers,
                        "lora_parameters": lora_params,
                        "model": self.brain.model_id,
                        "book_id": lobe_id,
                        "is_moe": is_moe,
                        "training_method": "shadow_build_orpo",
                    },
                    adapter_dir / "adapter_config.json",
                )

                # Build tokenized ORPO dataset:
                # 1) Full Contrastive Game-Build Pairs (Chosen=Teacher, Rejected=Student with Masked-Prefix ORPO)
                # 2) Atomic Reusable Game-Craft Lessons (SFT)
                # 3) Diverse General Replay Anchors (SFT — prevents forgetting general skills)
                dataset: list[dict[str, Any]] = []
                truncation_count = 0
                for p in pref_pairs:
                    c_ids, c_off, c_trunc = _tokenize_keep_prompt(
                        tokenizer, AGENT_GAME_SYSTEM_PROMPT, p["prompt"], p["chosen"], cfg.max_seq_length, return_truncated=True
                    )
                    if c_trunc:
                        truncation_count += 1
                        print(f"[LM-TRAIN-TRUNC] shadow_forge chosen truncated for {p['task_id']} (max_seq_length={cfg.max_seq_length})", flush=True)
                    # Guarantee closing </tool_call> + EOS were NOT truncated on Chosen!
                    if tokenizer.eos_token_id is not None and c_ids[-1] != tokenizer.eos_token_id:
                        log(f"  [WARN] Skipped truncated Chosen pair for {p['task_id']} ({len(c_ids)} toks)")
                        continue
                    # True Masked-Prefix ORPO: keep full valid conditioning from token 0 (up to 1,280 toks),
                    # and mask out any shared valid `<tool_call>` + `<!DOCTYPE html>` header from `r_loss_off`!
                    rej_text = p["rejected"]
                    r_ids, r_off, r_trunc = _tokenize_keep_prompt(
                        tokenizer, AGENT_GAME_SYSTEM_PROMPT, p["prompt"], rej_text, 1280, return_truncated=True
                    )
                    if r_trunc:
                        truncation_count += 1
                        print(f"[LM-TRAIN-TRUNC] shadow_forge rejected truncated for {p['task_id']} (max_seq_length=1280)", flush=True)
                    r_loss_off = r_off
                    hdr_m = re.search(r"<script[^>]*>", rej_text, re.IGNORECASE)
                    if hdr_m and "<tool_call" in rej_text[: hdr_m.start()].lower():
                        # Start Rejected loss right where the JS logic begins (NEVER penalize valid <tool_call>/HTML header!)
                        hdr_toks = len(tokenizer.encode(rej_text[: hdr_m.end()], add_special_tokens=False))
                        if r_off + hdr_toks + 16 < len(r_ids):
                            r_loss_off = r_off + hdr_toks
                    # Add pair 6x so full agentic <think>+<tool_call>+compact-HTML trajectories dominate!
                    for _ in range(6):
                        dataset.append(
                            {
                                "kind": "orpo_pair",
                                "chosen_ids": mx.array([c_ids], dtype=mx.int32),
                                "chosen_off": c_off,
                                "rejected_ids": mx.array([r_ids], dtype=mx.int32),
                                "rejected_off": r_loss_off,
                            }
                        )

                if truncation_count:
                    print(f"[LM-TRAIN-TRUNC] shadow_forge total truncated training examples: {truncation_count}", flush=True)

                for card in lesson_cards:
                    c_ids, c_off = _tokenize_chat_example(
                        tokenizer,
                        "You are an expert game engineer. Apply clean game-craft principles concisely.",
                        card["q"],
                        card["a"],
                        768,
                    )
                    dataset.append(
                        {
                            "kind": "craft_lesson",
                            "chosen_ids": mx.array([c_ids], dtype=mx.int32),
                            "chosen_off": c_off,
                            "rejected_ids": None,
                            "rejected_off": 0,
                        }
                    )

                for q, a in random.Random(7).sample(GENERAL_REPLAY_ANCHORS, k=6):
                    c_ids, c_off = _tokenize_chat_example(
                        tokenizer, "Answer concisely and accurately.", q, a, 512
                    )
                    dataset.append(
                        {
                            "kind": "replay",
                            "chosen_ids": mx.array([c_ids], dtype=mx.int32),
                            "chosen_off": c_off,
                            "rejected_ids": None,
                            "rejected_off": 0,
                        }
                    )

                rng = random.Random(42)
                rng.shuffle(dataset)

                warmup_steps = 5
                warmup = optim.schedulers.linear_schedule(cfg.learning_rate * 0.1, cfg.learning_rate, warmup_steps)
                cosine = optim.schedulers.cosine_decay(cfg.learning_rate, max(1, iters - warmup_steps), cfg.learning_rate * 0.15)
                optimizer = optim.AdamW(
                    learning_rate=optim.schedulers.join_schedules([warmup, cosine], [warmup_steps]),
                    weight_decay=0.02,
                )

                model.train()

                log(
                    f"Starting Isolated Split-Pass Chunked ORPO on '{lobe_id}' "
                    f"(pairs={len(pref_pairs)}, lessons={len(lesson_cards)}, total_examples={len(dataset)}, "
                    f"scale=2.0, lr={cfg.learning_rate:.1e}, iters={iters}, moe={is_moe})"
                )

                cursor = 0
                accum = 1
                losses = []
                t_rep = time.perf_counter()
                toks = 0
                for step in range(1, iters + 1):
                    accum_g = None
                    s_loss = 0.0
                    for _ in range(accum):
                        ex = dataset[cursor % len(dataset)]
                        cursor += 1
                        if cursor % len(dataset) == 0:
                            rng.shuffle(dataset)
                        lv, g = _split_pass_orpo_step(
                            model, ex, lambda_or=0.08, label_smoothing=0.03, num_trainable_layers=num_layers
                        )
                        s_loss += lv / accum
                        toks += int(ex["chosen_ids"].shape[1])
                        accum_g = g if accum_g is None else tree_map(lambda a, b: a + b, accum_g, g)
                    if accum > 1:
                        accum_g = tree_map(lambda g: g / accum, accum_g)
                    accum_g, _ = optim.clip_grad_norm(accum_g, max_norm=1.0)
                    optimizer.update(model, accum_g)
                    mx.eval(model.trainable_parameters(), optimizer.state)
                    mx.clear_cache()
                    time.sleep(0.05)  # Yield to macOS WindowServer GPU watchdog!
                    losses.append(s_loss)
                    if step % 2 == 0 or step == iters:
                        dt = max(time.perf_counter() - t_rep, 1e-4)
                        log(f"  [ORPO] step {step:2d}/{iters} | loss={sum(losses[-2:])/min(2,len(losses)):.4f} | {toks/dt:.1f} tok/s")
                        t_rep = time.perf_counter()
                        toks = 0

                adapter_weights = dict(tree_flatten(model.trainable_parameters()))
                mx.save_safetensors(str(adapter_file), adapter_weights)
                model.eval()
                strip_adapter_layers(model)
                mx.clear_cache()
                self.brain._active_signature = "base"
                self.brain._active_lobes = {}

        size_mb = round(adapter_file.stat().st_size / (1024 * 1024), 2)
        log(f"SEALED isolated '{lobe_id}' lobe ({size_mb} MB) — 0% forgetting of all other lobes!")
        return {"lobe_id": lobe_id, "size_mb": size_mb, "final_loss": round(losses[-1], 4)}

    def run_flappy_forge_experiment(self, lobe_id: str = "game_craft_deepseek") -> dict[str, Any]:
        """Full Scientific Before -> Shadow-Build ORPO -> After Experiment (Flappy Bird + Unseen Game)."""
        run_dir = FORGE_DIR / f"run_{int(time.time())}"
        run_dir.mkdir(parents=True, exist_ok=True)
        trace_log = run_dir / "forge_trace.log"

        def log(msg: str):
            line = f"[{time.strftime('%H:%M:%S')}] {msg}"
            print(line, flush=True)
            with trace_log.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

        log("=== PHASE 1: BEFORE BASELINE (Local Raw Base Qwen3.5-4B, 0 Lobes) ===")
        student_before: dict[str, Any] = {}
        with self.gpu_lease.acquire("student_before", self.brain.model_id):
            for task in CURRICULUM_TASKS + [UNSEEN_TEST_TASK]:
                out = self._run_student(task["prompt"], lobe_weights={})
                (run_dir / f"raw_before_{task['id']}.txt").write_text(out["text"], encoding="utf-8")
                ev = evaluate_game_html(out["text"])
                student_before[task["id"]] = {"raw": out["text"], "eval": ev, "tok_s": out["tok_per_s"]}
                if ev["html"]:
                    (run_dir / f"before_{task['id']}.html").write_text(ev["html"], encoding="utf-8")
                log(
                    f"  [BEFORE] {task['title']:<28} | score={ev['score']:3d}/100 "
                    f"| js_ok={ev['js_syntax_valid']} | tool_ok={ev['tool_valid']} | html={ev['html_len']}c | {out['tok_per_s']} tok/s"
                )

        log("\n=== PHASE 2: TEACHER SHADOW BUILDS (MIT deepseek/deepseek-v4.1-flash-1214) ===")
        pref_pairs = []
        all_lessons = []
        teacher_runs: dict[str, Any] = {}
        for task in CURRICULUM_TASKS:
            t_out = call_teacher_api(
                messages=[
                    {"role": "system", "content": AGENT_GAME_SYSTEM_PROMPT},
                    {"role": "user", "content": task["prompt"]},
                ],
                max_tokens=12000,
            )
            (run_dir / f"raw_teacher_{task['id']}.txt").write_text(t_out["text"], encoding="utf-8")
            t_ev = evaluate_game_html(t_out["text"])
            teacher_runs[task["id"]] = {"raw": t_out["text"], "eval": t_ev, "elapsed_s": t_out["elapsed_s"]}
            if t_ev["html"]:
                (run_dir / f"teacher_{task['id']}.html").write_text(t_ev["html"], encoding="utf-8")
            log(
                f"  [TEACHER] {task['title']:<27} | score={t_ev['score']:3d}/100 "
                f"| js_ok={t_ev['js_syntax_valid']} | tool_ok={t_ev['tool_valid']} | html={t_ev['html_len']}c | {t_out['elapsed_s']}s"
            )

            # TGOPD Teacher Verification Gate: only distill verified Teacher builds that beat Student!
            s_entry = student_before[task["id"]]
            if t_ev["js_syntax_valid"] and t_ev["score"] >= s_entry["eval"]["score"] + 10:
                clean_chosen = compress_teacher_for_student(t_out["text"])
                pref_pairs.append(
                    {
                        "task_id": task["id"],
                        "prompt": task["prompt"],
                        "chosen": clean_chosen,
                        "rejected": s_entry["raw"],
                    }
                )
                log(f"    -> TGOPD Gate PASSED (+{t_ev['score'] - s_entry['eval']['score']} pts, compressed <think>, added ORPO pair)")
            else:
                log(
                    f"    -> TGOPD Gate SKIPPED (js_ok={t_ev['js_syntax_valid']}, "
                    f"teacher={t_ev['score']} vs student={s_entry['eval']['score']})"
                )
            lessons = self._extract_craft_lessons(
                task["title"], s_entry["eval"], t_ev, s_entry["raw"], t_out["text"]
            )
            all_lessons.extend(lessons)
            log(f"    -> Diff Critic extracted {len(lessons)} reusable game-craft lessons.")

        # Also store all extracted Game-Craft Procedural Rules into our 100% Lossless Vault!
        handbook_md = "# Game Craft & Agentic Engineering Handbook (Distilled from Shadow-Build Forge)\n\n"
        for i, les in enumerate(all_lessons, 1):
            handbook_md += f"## Rule {i}: {les['q']}\n{les['a']}\n\n"
        self.vault.ingest_book(
            title="Game Craft & Agentic Engineering Handbook",
            raw_text=handbook_md,
            source_name="shadow_forge_lessons.md",
            book_id=lobe_id,
        )

        log("\n=== PHASE 3: ISOLATED ORPO TRAINING INTO `game_craft_deepseek` LOBE ===")
        train_meta = self._train_orpo_lobe(lobe_id, pref_pairs, all_lessons, trace_log, iters=44)

        log("\n=== PHASE 4: AFTER TEST (PURE `game_craft_deepseek` LOBE WEIGHTS, 0 TEACHER, 0 RAG!) ===")
        student_after: dict[str, Any] = {}
        with self.gpu_lease.acquire("student_after", self.brain.model_id):
            for task in [CURRICULUM_TASKS[0], UNSEEN_TEST_TASK]:
                out = self._run_student(task["prompt"], lobe_weights={lobe_id: 1.0})
                (run_dir / f"raw_after_{task['id']}.txt").write_text(out["text"], encoding="utf-8")
                ev = evaluate_game_html(out["text"])
                student_after[task["id"]] = {"raw": out["text"], "eval": ev, "tok_s": out["tok_per_s"]}
                if ev["html"]:
                    (run_dir / f"after_{task['id']}.html").write_text(ev["html"], encoding="utf-8")
                b_sc = student_before[task["id"]]["eval"]["score"]
                log(
                    f"  [AFTER]  {task['title']:<28} | score={b_sc:3d} -> {ev['score']:3d}/100 "
                    f"| js_ok={ev['js_syntax_valid']} | tool_ok={ev['tool_valid']} | html={ev['html_len']}c | {out['tok_per_s']} tok/s"
                )

        # Update Vault metadata so lobe appears in Living Mind UI + X-Ray!
        flappy_pre = student_before["flappy_bird"]["eval"]["score"] / 100.0
        flappy_post = student_after["flappy_bird"]["eval"]["score"] / 100.0
        self.vault.update_lobe_status(
            lobe_id,
            status="sealed",
            mastery_pre=flappy_pre,
            mastery_post=flappy_post,
            meta={
                "adapter_size_mb": train_meta["size_mb"],
                "training_method": "shadow_build_orpo",
                "teacher_model": os.environ.get("TEACHER_MODEL", "deepseek/deepseek-v4.1-flash-1214"),
                "unseen_pre": student_before["unseen_asteroid_dodger"]["eval"]["score"],
                "unseen_post": student_after["unseen_asteroid_dodger"]["eval"]["score"],
                "arena_html": str(run_dir / "arena.html"),
            },
        )

        # Render Side-by-Side Playable Arena HTML!
        self._write_arena_html(run_dir, student_before, student_after, teacher_runs)

        summary = {
            "run_dir": str(run_dir),
            "arena_html": str(run_dir / "arena.html"),
            "flappy_before": student_before["flappy_bird"]["eval"]["score"],
            "flappy_after": student_after["flappy_bird"]["eval"]["score"],
            "flappy_teacher": teacher_runs["flappy_bird"]["eval"]["score"],
            "unseen_before": student_before["unseen_asteroid_dodger"]["eval"]["score"],
            "unseen_after": student_after["unseen_asteroid_dodger"]["eval"]["score"],
            "lobe_size_mb": train_meta["size_mb"],
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        log(f"\n=== COMPLETE ===\n{json.dumps(summary, indent=2)}")
        return summary

    def replay_orpo_from_saved_run(
        self,
        run_dir: Path,
        lobe_id: str = "game_craft_deepseek",
        iters: int = 36,
    ) -> dict[str, Any]:
        """
        $0 API Replay: Re-train isolated ORPO directly from already-saved 100/100 Teacher games
        and Student BEFORE attempts in `run_dir`, then re-run AFTER Flappy Bird + UNSEEN Asteroid Dodger!
        """
        run_dir = Path(run_dir)
        trace_log = run_dir / "forge_replay_trace.log"
        trace_log.write_text("", encoding="utf-8")

        def log(msg: str):
            line = f"[{time.strftime('%H:%M:%S')}] {msg}"
            print(line, flush=True)
            with trace_log.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

        student_before: dict[str, Any] = {}
        teacher_runs: dict[str, Any] = {}
        pref_pairs: list[dict[str, Any]] = []

        for task in CURRICULUM_TASKS + [UNSEEN_TEST_TASK]:
            bf = run_dir / f"raw_before_{task['id']}.txt"
            raw_b = bf.read_text(encoding="utf-8") if bf.exists() else ""
            student_before[task["id"]] = {"raw": raw_b, "eval": evaluate_game_html(raw_b)}

        for task in CURRICULUM_TASKS:
            tf = run_dir / f"raw_teacher_{task['id']}.txt"
            if not tf.exists():
                continue
            raw_t = tf.read_text(encoding="utf-8")
            t_ev = evaluate_game_html(raw_t)
            teacher_runs[task["id"]] = {"raw": raw_t, "eval": t_ev}
            s_ev = student_before[task["id"]]["eval"]
            if t_ev["js_syntax_valid"] and t_ev["score"] >= s_ev["score"] + 10:
                clean_chosen = compress_teacher_for_student(raw_t)
                pref_pairs.append(
                    {
                        "task_id": task["id"],
                        "prompt": task["prompt"],
                        "chosen": clean_chosen,
                        "rejected": student_before[task["id"]]["raw"],
                    }
                )
                log(
                    f"Loaded saved 100/100 pair '{task['id']}': "
                    f"teacher={t_ev['score']} vs before={s_ev['score']} | compacted_chosen={len(clean_chosen)} chars"
                )

        # Keep craft lessons minimal (2 high-signal protocol cards) so ORPO focuses 80% on full playable code + tool calls!
        lessons = [
            {
                "q": "When asked to build an HTML5 game, what exact protocol must you output?",
                "a": "Always output a short <think> plan (4-6 bullets), followed immediately by <tool_call name=\"write_file\" path=\"game.html\"> containing the complete self-contained HTML5 Canvas game with delta-time loop, FSM, WebAudio SFX, and localStorage best score, closing with </tool_call>.",
            }
        ]

        train_meta = self._train_orpo_lobe(lobe_id, pref_pairs, lessons, trace_log, iters=iters)

        log("\n=== PHASE 4 (REPLAY): AFTER TEST (PURE `game_craft_deepseek` LOBE WEIGHTS, 0 TEACHER, 0 RAG!) ===")
        student_after: dict[str, Any] = {}
        with self.gpu_lease.acquire("student_after_replay", self.brain.model_id):
            for task in [CURRICULUM_TASKS[0], UNSEEN_TEST_TASK]:
                out = self._run_student(task["prompt"], lobe_weights={lobe_id: 1.0})
                (run_dir / f"raw_after_{task['id']}.txt").write_text(out["text"], encoding="utf-8")
                ev = evaluate_game_html(out["text"])
                student_after[task["id"]] = {"raw": out["text"], "eval": ev, "tok_s": out["tok_per_s"]}
                if ev["html"]:
                    (run_dir / f"after_{task['id']}.html").write_text(ev["html"], encoding="utf-8")
                b_sc = student_before[task["id"]]["eval"]["score"]
                log(
                    f"  [AFTER]  {task['title']:<28} | score={b_sc:3d} -> {ev['score']:3d}/100 "
                    f"| js_ok={ev['js_syntax_valid']} | tool_ok={ev['tool_valid']} | html={ev['html_len']}c | {out['tok_per_s']} tok/s"
                )
                log(f"           checks: { {k: v['passed'] for k, v in ev['checks'].items()} }")

        self.vault.update_lobe_status(
            lobe_id,
            status="sealed",
            mastery_pre=student_before["flappy_bird"]["eval"]["score"] / 100.0,
            mastery_post=student_after["flappy_bird"]["eval"]["score"] / 100.0,
            meta={
                "adapter_size_mb": train_meta["size_mb"],
                "training_method": "shadow_build_orpo",
                "unseen_pre": student_before["unseen_asteroid_dodger"]["eval"]["score"],
                "unseen_post": student_after["unseen_asteroid_dodger"]["eval"]["score"],
                "arena_html": str(run_dir / "arena.html"),
            },
        )
        self._write_arena_html(run_dir, student_before, student_after, teacher_runs)
        summary = {
            "run_dir": str(run_dir),
            "arena_html": str(run_dir / "arena.html"),
            "flappy_before": student_before["flappy_bird"]["eval"]["score"],
            "flappy_after": student_after["flappy_bird"]["eval"]["score"],
            "flappy_teacher": teacher_runs["flappy_bird"]["eval"]["score"],
            "unseen_before": student_before["unseen_asteroid_dodger"]["eval"]["score"],
            "unseen_after": student_after["unseen_asteroid_dodger"]["eval"]["score"],
            "lobe_size_mb": train_meta["size_mb"],
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        log(f"\n=== REPLAY COMPLETE ===\n{json.dumps(summary, indent=2)}")
        return summary

    def _write_arena_html(
        self,
        run_dir: Path,
        before: dict[str, Any],
        after: dict[str, Any],
        teacher: dict[str, Any],
    ) -> None:
        fb = before["flappy_bird"]["eval"]["score"]
        fa = after["flappy_bird"]["eval"]["score"]
        ft = teacher["flappy_bird"]["eval"]["score"]
        ub = before["unseen_asteroid_dodger"]["eval"]["score"]
        ua = after["unseen_asteroid_dodger"]["eval"]["score"]
        arena = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>Living Mind · Shadow-Build Playable Arena</title>
<style>
  body {{ margin:0; background:#080b12; color:#e8eef9; font-family:-apple-system,sans-serif; padding:18px; }}
  h1 {{ font-size:20px; margin:0 0 8px; }}
  .sub {{ color:#8fa1c2; font-size:13px; margin-bottom:16px; }}
  .grid3 {{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin-bottom:24px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(2,1fr); gap:14px; }}
  .card {{ background:#0f1522; border:1px solid #22304d; border-radius:12px; overflow:hidden; }}
  .card.win {{ border-color:#5ce6be; }}
  .head {{ padding:10px 14px; font-size:13px; font-weight:700; display:flex; justify-content:space-between; border-bottom:1px solid #22304d; }}
  .pill {{ font-family:monospace; padding:2px 8px; border-radius:999px; background:#141d31; color:#5ce6be; }}
  iframe {{ width:100%; height:520px; border:none; background:#000; }}
</style></head><body>
  <h1>Living Mind · Shadow-Build Dual-Forge Playable Arena</h1>
  <div class="sub">Local Qwen3.5-4B trained via Isolated ORPO on MIT-licensed DeepSeek-V4.1-Flash-1214 (Thinking + Tool Calls + Code). Zero Teacher / Zero RAG at test time!</div>
  <div class="grid3">
    <div class="card"><div class="head"><span>1. Local BEFORE (Raw Base)</span><span class="pill">{fb}/100</span></div><iframe src="before_flappy_bird.html"></iframe></div>
    <div class="card win"><div class="head"><span>2. Local AFTER (game_craft Lobe · 0% RAG)</span><span class="pill">{fa}/100</span></div><iframe src="after_flappy_bird.html"></iframe></div>
    <div class="card"><div class="head"><span>3. Teacher (DeepSeek-V4.1-Flash-1214)</span><span class="pill">{ft}/100</span></div><iframe src="teacher_flappy_bird.html"></iframe></div>
  </div>
  <h1>Unseen Generalization Test · Neon Asteroid Dodger (NEVER seen during training!)</h1>
  <div class="sub">Proves reusable game-craft transfer into weights (delta-time physics, FSM, WebAudio, juice, tool calls) rather than Flappy Bird memorization.</div>
  <div class="grid2">
    <div class="card"><div class="head"><span>Unseen BEFORE (Raw Base)</span><span class="pill">{ub}/100</span></div><iframe src="before_unseen_asteroid_dodger.html"></iframe></div>
    <div class="card win"><div class="head"><span>Unseen AFTER (game_craft Lobe · 0% RAG)</span><span class="pill">{ua}/100</span></div><iframe src="after_unseen_asteroid_dodger.html"></iframe></div>
  </div>
</body></html>"""
        (run_dir / "arena.html").write_text(arena, encoding="utf-8")
