/**
 * dsh-living-mind — DeepSeek Harness Cordis plugin for Living Mind V3.
 *
 * Surfaces:
 *   - Durable auto-spawning CPU-only Bridge (`127.0.0.1:8788`, 0.0 GB GPU RAM)
 *   - 6 native DSH tools: lm_route_lobes, lm_vault_search, lm_verify_quotes,
 *     lm_memorize, lm_manage_lobes, lm_run_sleep_study
 *   - Dynamic `ctx.systemPrompt` section telling the model exactly when & how
 *     to invoke Living Mind tools and which cartridges are currently active
 *   - Automatic turn-end detection (`agent/turn-stopping`) so explicit
 *     "remember/memorize/study this" teachings auto-ingest & queue learning
 *   - Slash commands `/living-mind` and `/memorize`
 *   - Strict Typert Remotes (`living-mind/*`) powering the Living Mind Hub page,
 *     chat turnTail tool-icon strip, composer pill, and Settings row
 */
import type { Context } from '@deepseek-ai/cordis'
import { defineTool } from '@deepseek-ai/dsh-tools'
import { TypertRemoteService } from '@deepseek-ai/dsh-typert-protocol'
import type {} from '@deepseek-ai/dsh-commands'
import type {} from '@deepseek-ai/dsh-tools'
import type {} from '@deepseek-ai/dsh-system-prompt'
import { LivingMindBridgeClient } from './bridge.ts'
import { Config, readLivingMindConfig } from './config.ts'
import {
  LM_HOST_CONTRIBUTION,
  type LivingMindActionResultWire,
  type LivingMindHubWire,
  type LivingMindLobeWire,
  type LivingMindSleepJobWire,
  type LivingMindToolEventWire,
} from './wire.ts'

export { Config, readLivingMindConfig } from './config.ts'
export type { LivingMindConfigValues } from './config.ts'
export { LivingMindBridgeClient } from './bridge.ts'
export type {
  LivingMindActionResultWire,
  LivingMindHubWire,
  LivingMindLobeWire,
  LivingMindSleepJobWire,
  LivingMindToolEventWire,
} from './wire.ts'

export const name = 'living-mind'
export const inject = ['tools', 'commands']

interface RawBridgeHub {
  connected?: boolean
  config?: { auto_memorize?: boolean; auto_sleep_study?: boolean }
  stats?: {
    total_lobes?: number
    sealed_lobes?: number
    pinned_lobes?: number
    total_lobe_mb?: number
    total_vault_words?: number
    total_vault_passages?: number
    pending_sleep_jobs?: number
    gpu_overhead_gb?: number
  }
  gpu_lease?: { holder?: string; pid?: number } | null
  worker_running?: boolean
  lobes?: LivingMindLobeWire[]
  sleep_jobs?: LivingMindSleepJobWire[]
  recent_tools?: LivingMindToolEventWire[]
  benchmarks?: Record<string, unknown>
}

interface TypertRegistryLike {
  register(contribution: typeof LM_HOST_CONTRIBUTION): () => void | Promise<void>
}

function offlineHub(enabled: boolean, autoMemorize: boolean, autoSleepStudy: boolean, note: string): LivingMindHubWire {
  return {
    connected: false,
    enabled,
    autoMemorize,
    autoSleepStudy,
    workerRunning: false,
    gpuLeaseHolder: null,
    totalLobes: 0,
    sealedLobes: 0,
    pinnedLobes: 0,
    totalLobeMb: 0,
    totalVaultWords: 0,
    totalVaultPassages: 0,
    pendingSleepJobs: 0,
    gpuOverheadGb: 0,
    lobes: [],
    sleepJobs: [],
    recentTools: [],
    benchmarksJson: '{}',
    note,
  }
}

function toHubWire(raw: RawBridgeHub, enabled: boolean): LivingMindHubWire {
  const st = raw.stats ?? {}
  const lease = raw.gpu_lease
  return {
    connected: true,
    enabled,
    autoMemorize: raw.config?.auto_memorize !== false,
    autoSleepStudy: raw.config?.auto_sleep_study !== false,
    workerRunning: raw.worker_running === true,
    gpuLeaseHolder: lease?.holder ? `${lease.holder} (PID ${lease.pid ?? '?'})` : null,
    totalLobes: st.total_lobes ?? 0,
    sealedLobes: st.sealed_lobes ?? 0,
    pinnedLobes: st.pinned_lobes ?? 0,
    totalLobeMb: st.total_lobe_mb ?? 0,
    totalVaultWords: st.total_vault_words ?? 0,
    totalVaultPassages: st.total_vault_passages ?? 0,
    pendingSleepJobs: st.pending_sleep_jobs ?? 0,
    gpuOverheadGb: st.gpu_overhead_gb ?? 0,
    lobes: raw.lobes ?? [],
    sleepJobs: raw.sleep_jobs ?? [],
    recentTools: raw.recent_tools ?? [],
    benchmarksJson: JSON.stringify(raw.benchmarks ?? {}),
    note: null,
  }
}

interface LivingMindRemoteActions {
  hub: () => Promise<LivingMindHubWire>
  setSettings: (autoMemorize: boolean, autoSleepStudy: boolean) => Promise<LivingMindActionResultWire>
  updateLobe: (lobeId: string, patchJson: string) => Promise<LivingMindActionResultWire>
  deleteLobe: (lobeId: string) => Promise<LivingMindActionResultWire>
  studyLobe: (lobeId: string) => Promise<LivingMindActionResultWire>
  memorize: (title: string, content: string, filePath: string, domain: string, runNow: boolean) => Promise<LivingMindActionResultWire>
  searchVault: (query: string) => Promise<LivingMindActionResultWire>
  runSleep: () => Promise<LivingMindActionResultWire>
}

class LivingMindRemoteService extends TypertRemoteService {
  private readonly actions: LivingMindRemoteActions

  constructor(ctx: Context, actions: LivingMindRemoteActions) {
    super(ctx, 'livingMindRemote', { namespace: 'livingMind' })
    this.actions = actions
  }

  async hub(): Promise<LivingMindHubWire> {
    return this.actions.hub()
  }
  async setSettings(autoMemorize: boolean, autoSleepStudy: boolean): Promise<LivingMindActionResultWire> {
    return this.actions.setSettings(autoMemorize, autoSleepStudy)
  }
  async updateLobe(lobeId: string, patchJson: string): Promise<LivingMindActionResultWire> {
    return this.actions.updateLobe(lobeId, patchJson)
  }
  async deleteLobe(lobeId: string): Promise<LivingMindActionResultWire> {
    return this.actions.deleteLobe(lobeId)
  }
  async studyLobe(lobeId: string): Promise<LivingMindActionResultWire> {
    return this.actions.studyLobe(lobeId)
  }
  async memorize(title: string, content: string, filePath: string, domain: string, runNow: boolean): Promise<LivingMindActionResultWire> {
    return this.actions.memorize(title, content, filePath, domain, runNow)
  }
  async searchVault(query: string): Promise<LivingMindActionResultWire> {
    return this.actions.searchVault(query)
  }
  async runSleep(): Promise<LivingMindActionResultWire> {
    return this.actions.runSleep()
  }
}

export function buildLivingMindPromptSection(hub: LivingMindHubWire | null): string {
  const pinned = (hub?.lobes ?? []).filter((l) => l.pinned && l.enabled).map((l) => `${l.name} (${l.lobe_id})`)
  const sealedCount = hub?.sealedLobes ?? 0
  const words = hub?.totalVaultWords ?? 0
  const pinnedLine = pinned.length > 0
    ? `Currently pinned cartridges: ${pinned.join(', ')}.`
    : 'No cartridges manually pinned (Auto-Router selects matching cartridges on demand).'

  return [
    '## Living Mind V3 — Neural Cartridges & 100% Lossless Vault',
    `You have direct access to Living Mind (${sealedCount} sealed Qwen 4 cartridges, ${words.toLocaleString()} lossless indexed words across Bible, College OpenStax Textbooks, Gaming AAA, Chess, and user books — running on CPU at 0 GB GPU RAM).`,
    pinnedLine,
    '',
    'When to call Living Mind tools:',
    '- `lm_route_lobes`: Call FIRST whenever a question involves books, Bible verses, college Physics/Math/Chemistry/Biology, Blender/Godot 3D workflows, Chess, or any previously memorized user topic. Returns matching cartridges + exact HippoRAG 2 evidence in <100 ms.',
    '- `lm_vault_search`: Call whenever you need exact passages, formulas, chapters, or cross-book links from the Lossless Vault.',
    '- `lm_verify_quotes`: Call BEFORE returning direct quotes from the Bible or any memorized book so every quote is verified word-for-word.',
    '- `lm_memorize`: Call IMMEDIATELY when the user says "remember this", "memorize this", "study this book", shares a local book/doc path (.txt/.md/.pdf) to learn, or teaches you a permanent rule/fact/preference. Automatically indexes into the Lossless Vault and queues cartridge weight study.',
    '- `lm_manage_lobes`: Call when the user asks to list, pin, unpin, enable, disable, rename, or inspect their cartridges.',
    '- `lm_run_sleep_study`: Call ONLY when the user asks to immediately run GPU sleep-time cartridge training (safely pauses & restores Splash under strict One-Model-at-a-Time GPU leasing).',
  ].join('\n')
}

export function apply(ctx: Context, rawConfig: unknown): void {
  const readCfg = () => readLivingMindConfig(rawConfig)
  const bridge = new LivingMindBridgeClient(readCfg)

  const fetchHub = async (): Promise<LivingMindHubWire> => {
    const cfg = readCfg()
    if (!cfg.enabled) return offlineHub(false, cfg.autoMemorize, cfg.autoSleepStudy, 'Living Mind plugin disabled in Settings.')
    const res = await bridge.request<RawBridgeHub>('GET', '/api/hub')
    if (!res.ok) return offlineHub(true, cfg.autoMemorize, cfg.autoSleepStudy, res.error)
    return toHubWire(res.data, true)
  }

  // Warm the CPU-only Bridge in background when DSH starts (non-blocking, 0 GB GPU RAM!)
  if (readCfg().enabled) {
    void bridge.ensureRunning()
  }

  // --- 1) Dynamic System Prompt Section (exact tool instructions + active cartridges) ---
  let cachedHub: LivingMindHubWire | null = null
  const fetchHubCached = async (): Promise<LivingMindHubWire> => {
    const h = await fetchHub()
    if (h.connected) cachedHub = h
    return h
  }
  ctx.inject(['systemPrompt'], (spCtx) => {
    const sp = (spCtx as unknown as {
      systemPrompt?: {
        section?: (opts: {
          name: string
          order: number
          text: () => string
          interpolate?: boolean
        }) => () => void
      }
    }).systemPrompt
    if (sp && typeof sp.section === 'function') {
      const dispose = sp.section({
        name: 'living-mind:guidance',
        order: 420,
        interpolate: false,
        text: () => {
          if (!readCfg().enabled) return ''
          return buildLivingMindPromptSection(cachedHub)
        },
      })
      spCtx.effect(() => () => { if (typeof dispose === 'function') dispose() }, 'dsh-living-mind: system-prompt')
    }
  })

  // Warm cached hub snapshot asynchronously (non-blocking, 0 GB GPU)
  if (readCfg().enabled) {
    void fetchHubCached().catch(() => undefined)
  }

  // --- 2) Automatic Turn-End Memorize Detector (Passive, NEVER intercepts waterfall!) ---
  // NOTE: Do NOT listen on `agent/pre-step` — in `@deepseek-ai/dsh-agent-loop`,
  // `agent/pre-step` is a Cordis `waterfall` middleware whose return value MUST be
  // `{ kind: "enter" | "reject", ... }`. Using passive `session/event` + serial
  // `agent/turn-stopping` guarantees we can NEVER disrupt or fail a chat turn!
  const anyCtx = ctx as unknown as { on?: (ev: string, fn: (...args: unknown[]) => void) => () => void }
  if (typeof anyCtx.on === 'function') {
    const lastUserBySession = new Map<string, string>()
    const lastAsstBySession = new Map<string, string>()
    const extractText = (val: unknown): string => {
      if (typeof val === 'string') return val
      if (Array.isArray(val)) return val.map(extractText).filter(Boolean).join('\n')
      if (val && typeof val === 'object') {
        const o = val as Record<string, unknown>
        if (typeof o.text === 'string') return o.text
        if (typeof o.content === 'string') return o.content
        if (Array.isArray(o.content)) return extractText(o.content)
      }
      return ''
    }

    const offSession = anyCtx.on('session/event', (session: unknown, event: unknown) => {
      try {
        if (!readCfg().enabled || !readCfg().autoMemorize) return
        const sRec = (session && typeof session === 'object') ? (session as Record<string, unknown>) : null
        const eRec = (event && typeof event === 'object') ? (event as Record<string, unknown>) : null
        if (!eRec) return
        const sid = String(sRec?.id ?? eRec.sessionId ?? 'default')
        const kind = String(eRec.type ?? eRec.kind ?? '')
        const data = (eRec.data && typeof eRec.data === 'object') ? (eRec.data as Record<string, unknown>) : eRec
        if (kind.includes('user') || data.role === 'user') {
          const t = extractText(data.content ?? data.text ?? data.message)
          if (t.trim()) lastUserBySession.set(sid, t.trim())
        } else if (kind.includes('assistant') || data.role === 'assistant') {
          const t = extractText(data.content ?? data.text ?? data.message)
          if (t.trim()) lastAsstBySession.set(sid, t.trim())
        }
      } catch {
        // Passive observer: never disrupt chat loop
      }
    })

    const offStop = anyCtx.on('agent/turn-stopping', (payload: unknown) => {
      try {
        if (!readCfg().enabled || !readCfg().autoMemorize) return
        const rec = (payload && typeof payload === 'object') ? (payload as Record<string, unknown>) : null
        const sid = String(rec?.sessionId ?? rec?.id ?? 'default')
        const userText = lastUserBySession.get(sid) ?? extractText(rec?.userMessage ?? rec?.input)
        const asstText = lastAsstBySession.get(sid) ?? extractText(rec?.assistantMessage ?? rec?.output ?? rec?.text)
        if (!userText || userText.length < 16) return
        lastUserBySession.delete(sid)
        void bridge.request('POST', '/api/auto_detect', {
          user_text: userText.slice(0, 4000),
          assistant_text: asstText.slice(0, 2000),
          session_id: sid,
        })
      } catch {
        // Passive observer: never disrupt chat loop
      }
    })

    ctx.effect(() => () => {
      if (typeof offSession === 'function') offSession()
      if (typeof offStop === 'function') offStop()
    }, 'dsh-living-mind: auto-detect hooks')
  }

  // --- 3) Six Native Living Mind Tools ----------------------------------------
  let toolDisposers: Array<() => void> = []
  const syncTools = (): void => {
    const want = readCfg().enabled
    if (want && toolDisposers.length === 0) {
      toolDisposers = [
        ctx.tools.register(defineTool({
          name: 'lm_route_lobes',
          description: 'Route a query across all Living Mind neural cartridges (Bible, College Physics/Math/Chem/Bio, Gaming AAA, Chess, user books) in <10 ms CPU and return matching cartridges + exact HippoRAG 2 Vault passages.',
          parameters: {
            query: { type: 'string', required: true, description: 'The user question or topic to route.' },
            top_k: { type: 'integer', description: 'Number of exact Vault passages to return (default 3).' },
          },
          output: {
            schema: { type: 'object', additionalProperties: true, properties: { text: { type: 'string' } } },
            render: (_a, v) => [{ type: 'text', text: String((v as { text?: string }).text ?? '') }],
          },
          execute: async (args) => {
            const res = await bridge.request<{ route_ms: number; vault_ms: number; active_lobes: Array<{ book_id: string; title?: string; weight?: number }>; vault_hits: Array<{ book_title: string; chapter_title: string; text: string }> }>('POST', '/api/route', {
              query: String(args.query),
              include_vault: true,
              top_k: typeof args.top_k === 'number' ? args.top_k : 3,
            })
            if (!res.ok) return { text: `Living Mind offline: ${res.error}` }
            const d = res.data
            const lobesStr = d.active_lobes.map((a) => `${a.book_id} (${Math.round((a.weight ?? 1) * 100)}%)`).join(', ') || 'base'
            const hitsStr = d.vault_hits.map((h, i) => `[${i + 1}] ${h.book_title} · ${h.chapter_title}:\n${h.text}`).join('\n\n')
            return {
              ...d,
              text: `Living Mind Router (${d.route_ms} ms CPU) woke: ${lobesStr}\nVault (${d.vault_ms} ms):\n${hitsStr || '(no verbatim hits)'}`,
            }
          },
        })),
        ctx.tools.register(defineTool({
          name: 'lm_vault_search',
          description: 'Run exact Quad-Hybrid HippoRAG 2 PPR + FTS5 + vectorized int8 search across Living Mind\'s 100% lossless Vault (821K-word KJV Bible, OpenStax college textbooks, personal books).',
          parameters: {
            query: { type: 'string', required: true, description: 'Exact phrase, verse, formula, or multi-hop question.' },
            book_ids: { type: 'array', items: { type: 'string' }, description: 'Optional list of cartridge/book IDs to restrict search.' },
            top_k: { type: 'integer', description: 'Max passages to return (default 4).' },
          },
          output: {
            schema: { type: 'object', additionalProperties: true, properties: { text: { type: 'string' } } },
            render: (_a, v) => [{ type: 'text', text: String((v as { text?: string }).text ?? '') }],
          },
          execute: async (args) => {
            const res = await bridge.request<{ elapsed_ms: number; hits: Array<{ book_id: string; book_title: string; chapter_title: string; text: string; match_sources?: string[] }> }>('POST', '/api/vault/search', {
              query: String(args.query),
              book_ids: Array.isArray(args.book_ids) ? args.book_ids : undefined,
              top_k: typeof args.top_k === 'number' ? args.top_k : 4,
            })
            if (!res.ok) return { text: `Vault search failed: ${res.error}` }
            const d = res.data
            const body = d.hits.map((h, i) => `[${i + 1}] ${h.book_title} (${h.book_id}) · ${h.chapter_title} [${(h.match_sources ?? []).join(', ')}]:\n${h.text}`).join('\n\n')
            return { ...d, text: `HippoRAG 2 Vault Search (${d.elapsed_ms} ms, ${d.hits.length} hits):\n${body || 'No matches.'}` }
          },
        })),
        ctx.tools.register(defineTool({
          name: 'lm_verify_quotes',
          description: 'Verify every double-quoted excerpt in a draft answer character-for-character against Living Mind\'s 100% lossless Vault to guarantee zero misquoted verses or passages.',
          parameters: {
            text: { type: 'string', required: true, description: 'Draft answer containing double-quoted text to verify.' },
          },
          output: {
            schema: { type: 'object', additionalProperties: true, properties: { text: { type: 'string' } } },
            render: (_a, v) => [{ type: 'text', text: String((v as { text?: string }).text ?? '') }],
          },
          execute: async (args) => {
            const res = await bridge.request<{ elapsed_ms: number; verified: number; total: number; checks: Array<{ quote: string; verified: boolean; source?: { book_title: string } | null }> }>('POST', '/api/vault/verify_quotes', {
              text: String(args.text),
            })
            if (!res.ok) return { text: `Quote verification failed: ${res.error}` }
            const d = res.data
            const lines = d.checks.map((c) => `${c.verified ? 'VERIFIED' : 'UNVERIFIED'}: "${c.quote}" ${c.source ? `(${c.source.book_title})` : ''}`)
            return { ...d, text: `Quote Seal (${d.verified}/${d.total} verified in ${d.elapsed_ms} ms):\n${lines.join('\n') || 'No quotes found.'}` }
          },
        })),
        ctx.tools.register(defineTool({
          name: 'lm_memorize',
          description: 'Permanently memorize a fact, note, pasted text, or local book file (.txt/.md/.pdf) into Living Mind\'s Lossless Vault (instant, 0 GPU RAM) and queue isolated cartridge weight study.',
          parameters: {
            title: { type: 'string', description: 'Short descriptive title for this memory/book cartridge.' },
            content: { type: 'string', description: 'Text content to memorize (omit if supplying file_path).' },
            file_path: { type: 'string', description: 'Optional absolute path to a local .txt, .md, or .pdf book/doc to memorize.' },
            domain: { type: 'string', description: 'Branch/domain: knowledge_engineering, academic_college, gaming_aaa, critical_thinking, or custom_memory.' },
            run_now: { type: 'boolean', description: 'If true, also starts the safe One-Model GPU Sleep Study worker immediately.' },
          },
          output: {
            schema: { type: 'object', additionalProperties: true, properties: { text: { type: 'string' } } },
            render: (_a, v) => [{ type: 'text', text: String((v as { text?: string }).text ?? '') }],
          },
          execute: async (args) => {
            const res = await bridge.request<{ book: { book_id: string; title: string; word_count: number; passage_count: number }; sleep_job_id: number | null; elapsed_ms: number }>('POST', '/api/memorize', {
              title: typeof args.title === 'string' ? args.title : '',
              content: typeof args.content === 'string' ? args.content : '',
              file_path: typeof args.file_path === 'string' ? args.file_path : '',
              domain: typeof args.domain === 'string' ? args.domain : 'custom_memory',
              queue_study: true,
              run_now: Boolean(args.run_now),
            })
            if (!res.ok) return { text: `Memorize failed: ${res.error}` }
            const d = res.data
            return { ...d, text: `Memorized "${d.book.title}" (id=${d.book.book_id}, ${d.book.word_count} words, ${d.book.passage_count} passages) in ${d.elapsed_ms} ms. Queued Sleep Study job #${d.sleep_job_id ?? 'none'}.` }
          },
        })),
        ctx.tools.register(defineTool({
          name: 'lm_manage_lobes',
          description: 'List all Living Mind neural cartridges (names, domains, sizes MB, mastery %) or pin/unpin/enable/disable/rename a cartridge.',
          parameters: {
            action: { type: 'string', enum: ['list', 'pin', 'unpin', 'enable', 'disable', 'rename'], required: true, description: 'Management action.' },
            lobe_id: { type: 'string', description: 'Target cartridge ID (required for pin/unpin/enable/disable/rename).' },
            name: { type: 'string', description: 'New display name (when action=rename).' },
          },
          output: {
            schema: { type: 'object', additionalProperties: true, properties: { text: { type: 'string' } } },
            render: (_a, v) => [{ type: 'text', text: String((v as { text?: string }).text ?? '') }],
          },
          execute: async (args) => {
            const act = String(args.action)
            if (act === 'list') {
              const hub = await fetchHub()
              if (!hub.connected) return { text: `Living Mind offline: ${hub.note ?? ''}` }
              const lines = hub.lobes.map((l) => `- ${l.name} [${l.lobe_id}] · ${l.domain} · ${l.sealed ? `${l.size_mb} MB` : 'vault-only'}${l.pinned ? ' · PINNED' : ''}${!l.enabled ? ' · DISABLED' : ''}`)
              return { text: `Living Mind Cartridges (${hub.sealedLobes}/${hub.totalLobes} sealed, ${hub.totalLobeMb} MB total):\n${lines.join('\n')}` }
            }
            const lid = typeof args.lobe_id === 'string' ? args.lobe_id.trim() : ''
            if (!lid) return { text: 'lobe_id is required for this action.' }
            const patch: Record<string, unknown> = {}
            if (act === 'pin') patch.pinned = true
            if (act === 'unpin') patch.pinned = false
            if (act === 'enable') patch.enabled = true
            if (act === 'disable') patch.enabled = false
            if (act === 'rename') patch.name = String(args.name ?? '')
            const res = await bridge.request('POST', `/api/lobes/${encodeURIComponent(lid)}/update`, patch)
            return res.ok ? { text: `Updated cartridge '${lid}' (${act}).` } : { text: `Update failed: ${res.error}` }
          },
        })),
        ctx.tools.register(defineTool({
          name: 'lm_run_sleep_study',
          description: 'Start the One-Model-at-a-Time GPU Sleep-Study consolidation worker to train any pending queued books/notes into permanent 12.76 MB Qwen 4 cartridges (safely coordinates with modelctl).',
          parameters: {},
          output: {
            schema: { type: 'object', additionalProperties: true, properties: { text: { type: 'string' } } },
            render: (_a, v) => [{ type: 'text', text: String((v as { text?: string }).text ?? '') }],
          },
          execute: async () => {
            const res = await bridge.request<{ started: boolean; already_running: boolean; note: string }>('POST', '/api/sleep/run')
            if (!res.ok) return { text: `Sleep worker error: ${res.error}` }
            return { ...res.data, text: res.data.note }
          },
        })),
      ]
    } else if (!want && toolDisposers.length > 0) {
      for (const d of toolDisposers) d()
      toolDisposers = []
    }
  }
  ctx.effect(() => {
    syncTools()
    return () => {
      for (const d of toolDisposers) d()
      toolDisposers = []
    }
  }, 'dsh-living-mind: tools')
  ;(ctx as unknown as { on?: (n: string, fn: () => void) => void }).on?.('loader/volatile-update', () => syncTools())

  // --- 4) Slash Commands (`/living-mind` and `/memorize`) ---------------------
  ctx.effect(() => {
    const disposers: Array<() => void> = []
    const reg = (def: Parameters<Context['commands']['register']>[0]) => {
      const d = ctx.commands.register(def)
      disposers.push(typeof d === 'function' ? d : () => undefined)
    }
    const extractCmdInput = (arg: unknown): string => {
      if (typeof arg === 'string') return arg.trim()
      if (arg && typeof arg === 'object') {
        const o = arg as Record<string, unknown>
        return String(o.raw ?? o.args ?? o.input ?? '').trim()
      }
      return ''
    }
    reg({
      name: 'living-mind',
      description: 'Control Living Mind V3: /living-mind status | auto on|off | study | <text or /path/to/book>',
      handler: async (arg) => {
        const raw = extractCmdInput(arg)
        const low = raw.toLowerCase()
        if (!low || low === 'status') {
          const hub = await fetchHub()
          if (!hub.connected) return { kind: 'error', text: `Living Mind offline: ${hub.note ?? 'not connected'}` }
          return {
            kind: 'success',
            text: `Living Mind V3 Online (0 GB GPU overhead) · ${hub.sealedLobes} sealed cartridges (${hub.totalLobeMb} MB) · ${hub.totalVaultWords.toLocaleString()} lossless Vault words · Auto-Memorize=${hub.autoMemorize ? 'ON' : 'OFF'} · Pending Sleep Jobs=${hub.pendingSleepJobs}`,
          }
        }
        if (low === 'auto on' || low === 'auto off') {
          const on = low === 'auto on'
          const r = await bridge.request('POST', '/api/settings', { auto_memorize: on, auto_sleep_study: on })
          return r.ok ? { kind: 'success', text: `Living Mind Auto-Learn turned ${on ? 'ON' : 'OFF'}.` } : { kind: 'error', text: r.error }
        }
        if (low === 'study') {
          const r = await bridge.request<{ note: string }>('POST', '/api/sleep/run')
          return r.ok ? { kind: 'success', text: r.data.note } : { kind: 'error', text: r.error }
        }
        const isPath = raw.startsWith('/') || raw.startsWith('~/')
        const r = await bridge.request<{ book: { title: string; word_count: number }; sleep_job_id: number | null }>('POST', '/api/memorize', {
          file_path: isPath ? raw : '',
          content: isPath ? '' : raw,
          domain: 'custom_memory',
          queue_study: true,
        })
        return r.ok
          ? { kind: 'success', text: `Memorized "${r.data.book.title}" (${r.data.book.word_count} words) · Sleep job #${r.data.sleep_job_id ?? 'none'}` }
          : { kind: 'error', text: r.error }
      },
    })
    reg({
      name: 'memorize',
      description: 'Instantly memorize a fact, note, or book file path into Living Mind.',
      handler: async (arg) => {
        const raw = extractCmdInput(arg)
        if (!raw) return { kind: 'error', text: 'Usage: /memorize <fact, note, or /path/to/book.txt|.md|.pdf>' }
        const isPath = raw.startsWith('/') || raw.startsWith('~/')
        const r = await bridge.request<{ book: { title: string; word_count: number }; sleep_job_id: number | null }>('POST', '/api/memorize', {
          file_path: isPath ? raw : '',
          content: isPath ? '' : raw,
          domain: 'custom_memory',
          queue_study: true,
        })
        return r.ok
          ? { kind: 'success', text: `Memorized "${r.data.book.title}" (${r.data.book.word_count} words) & queued cartridge study #${r.data.sleep_job_id ?? 'none'}.` }
          : { kind: 'error', text: r.error }
      },
    })
    return () => {
      for (const d of disposers) d()
    }
  }, 'dsh-living-mind: commands')

  // --- 5) Typert Remote Service (`livingMind/*`) for Browser Hub UI ----------
  ctx.inject(['typert'], (remoteCtx) => {
    new LivingMindRemoteService(remoteCtx, {
      hub: fetchHubCached,
      setSettings: async (autoMemorize, autoSleepStudy) => {
        const r = await bridge.request('POST', '/api/settings', { auto_memorize: autoMemorize, auto_sleep_study: autoSleepStudy })
        return r.ok
          ? { ok: true, message: 'Settings saved', payloadJson: JSON.stringify(r.data) }
          : { ok: false, message: r.error, payloadJson: '{}' }
      },
      updateLobe: async (lobeId, patchJson) => {
        let patch: Record<string, unknown> = {}
        try { patch = JSON.parse(patchJson) } catch { return { ok: false, message: 'Invalid patch JSON', payloadJson: '{}' } }
        const r = await bridge.request('POST', `/api/lobes/${encodeURIComponent(lobeId)}/update`, patch)
        return r.ok
          ? { ok: true, message: `Updated ${lobeId}`, payloadJson: JSON.stringify(r.data) }
          : { ok: false, message: r.error, payloadJson: '{}' }
      },
      deleteLobe: async (lobeId) => {
        const r = await bridge.request('DELETE', `/api/lobes/${encodeURIComponent(lobeId)}`)
        return r.ok
          ? { ok: true, message: `Deleted ${lobeId}`, payloadJson: JSON.stringify(r.data) }
          : { ok: false, message: r.error, payloadJson: '{}' }
      },
      studyLobe: async (lobeId) => {
        const r = await bridge.request('POST', `/api/lobes/${encodeURIComponent(lobeId)}/study?run_now=true`)
        return r.ok
          ? { ok: true, message: `Queued study for ${lobeId}`, payloadJson: JSON.stringify(r.data) }
          : { ok: false, message: r.error, payloadJson: '{}' }
      },
      memorize: async (title, content, filePath, domain, runNow) => {
        const r = await bridge.request('POST', '/api/memorize', {
          title,
          content,
          file_path: filePath,
          domain: domain || 'custom_memory',
          queue_study: true,
          run_now: runNow,
        })
        return r.ok
          ? { ok: true, message: 'Memorized into Living Mind', payloadJson: JSON.stringify(r.data) }
          : { ok: false, message: r.error, payloadJson: '{}' }
      },
      searchVault: async (query) => {
        const r = await bridge.request('POST', '/api/vault/search', { query, top_k: 5 })
        return r.ok
          ? { ok: true, message: 'Search complete', payloadJson: JSON.stringify(r.data) }
          : { ok: false, message: r.error, payloadJson: '{}' }
      },
      runSleep: async () => {
        const r = await bridge.request<{ note?: string }>('POST', '/api/sleep/run')
        return r.ok
          ? { ok: true, message: r.data.note ?? 'Sleep worker started', payloadJson: JSON.stringify(r.data) }
          : { ok: false, message: r.error, payloadJson: '{}' }
      },
    })
    const reg = (remoteCtx as unknown as { typert?: TypertRegistryLike }).typert
      ?? (remoteCtx.get('typert') as unknown as TypertRegistryLike | undefined)
    if (reg && typeof reg.register === 'function') {
      const unregister = reg.register(LM_HOST_CONTRIBUTION)
      remoteCtx.effect(() => () => void unregister(), 'dsh-living-mind: typert remote')
    }
  })
}
