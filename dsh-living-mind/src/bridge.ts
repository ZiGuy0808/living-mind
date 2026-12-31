/**
 * Durable HTTP client + auto-spawning supervisor for Living Mind's CPU-only Bridge
 * (`living_mind/dsh_bridge.py` on 127.0.0.1:8788, 0.0 GB GPU RAM).
 */
import { spawn } from 'node:child_process'
import { existsSync, openSync } from 'node:fs'
import { join } from 'node:path'
import type { LivingMindConfigValues } from './config.ts'

export class LivingMindBridgeClient {
  private readonly getConfig: () => LivingMindConfigValues
  private spawnPromise: Promise<boolean> | null = null

  constructor(getConfig: () => LivingMindConfigValues) {
    this.getConfig = getConfig
  }

  private baseUrl(): string {
    return `http://127.0.0.1:${this.getConfig().bridgePort}`
  }

  async isHealthy(timeoutMs = 1500): Promise<boolean> {
    try {
      const ctrl = new AbortController()
      const t = setTimeout(() => ctrl.abort(), timeoutMs)
      const res = await fetch(`${this.baseUrl()}/health`, { signal: ctrl.signal })
      clearTimeout(t)
      return res.ok
    } catch {
      return false
    }
  }

  /**
   * Ensure the CPU-only Bridge daemon is alive. If stopped, spawns it cleanly
   * in a detached session (zero GPU memory!) and waits up to 8 seconds for /health.
   */
  async ensureRunning(): Promise<boolean> {
    if (await this.isHealthy(1200)) return true
    if (this.spawnPromise) return this.spawnPromise

    this.spawnPromise = (async () => {
      try {
        const cfg = this.getConfig()
        const py = join(cfg.livingMindDir, '.venv', 'bin', 'python')
        if (!existsSync(py)) return false
        const absDataDir = cfg.dataDir.startsWith('/') ? cfg.dataDir : join(cfg.livingMindDir, cfg.dataDir)
        const logFile = join(absDataDir, 'dsh_bridge.log')
        let outFd: number | 'ignore' = 'ignore'
        try {
          outFd = openSync(logFile, 'a')
        } catch {
          outFd = 'ignore'
        }
        const child = spawn(py, ['-m', 'living_mind.dsh_bridge', '--port', String(cfg.bridgePort)], {
          cwd: cfg.livingMindDir,
          detached: true,
          stdio: ['ignore', outFd, outFd],
          env: {
            ...process.env,
            PYTHONPATH: cfg.livingMindDir,
            LIVING_MIND_DATA: absDataDir,
            LIVING_MIND_DSH_PORT: String(cfg.bridgePort),
          },
        })
        child.unref()

        for (let i = 0; i < 20; i++) {
          await new Promise((r) => setTimeout(r, 400))
          if (await this.isHealthy(800)) return true
        }
        return false
      } catch {
        return false
      } finally {
        this.spawnPromise = null
      }
    })()

    return this.spawnPromise
  }

  async request<T>(method: 'GET' | 'POST' | 'DELETE', path: string, body?: unknown, timeoutMs = 15000): Promise<{ ok: true; data: T } | { ok: false; error: string }> {
    const alive = await this.ensureRunning()
    if (!alive) {
      return { ok: false, error: `Living Mind CPU Bridge offline on ${this.baseUrl()} (check livingMindDir in Settings).` }
    }
    try {
      const ctrl = new AbortController()
      const t = setTimeout(() => ctrl.abort(), timeoutMs)
      const res = await fetch(`${this.baseUrl()}${path}`, {
        method,
        headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal: ctrl.signal,
      })
      clearTimeout(t)
      const text = await res.text()
      let parsed: unknown = null
      try {
        parsed = text ? JSON.parse(text) : {}
      } catch {
        parsed = { raw: text }
      }
      if (!res.ok) {
        const msg = (parsed && typeof parsed === 'object' && 'detail' in parsed)
          ? String((parsed as { detail?: unknown }).detail)
          : `HTTP ${res.status}`
        return { ok: false, error: msg }
      }
      return { ok: true, data: parsed as T }
    } catch (err) {
      return { ok: false, error: err instanceof Error ? err.message : String(err) }
    }
  }
}
