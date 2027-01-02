/**
 * Browser half of dsh-living-mind — DeepSeek Harness native theme.
 *
 * Five native DSH surfaces:
 *   1. `sidebar.panellist` + `main` (id `living-mind`) — Full Living Mind Hub
 *      (KPI summary, Auto-Memorize/Sleep toggles, Benchmark tracker, full Lobe
 *      Manager with Pin/Enable/Rename/Re-Study/Delete, Instant Book/Fact Memorizer,
 *      Live HippoRAG 2 Vault Search, and Live Tool Activity Feed with unique SVG icons)
 *   2. `conversation.chat.turnTail` — Inline chat activity strip displaying unique
 *      custom SVG icons for every Living Mind tool used + woken cartridges + ms
 *   3. `conversation.chat.assistant-actions` — 1-click "Memorize" sparkle button
 *   4. `conversation.input.left` — Seamless inline composer pill & popover
 *   5. `settings.general.item` — Native Settings > General master row
 */
import { useEffect, useRef, useState } from 'react'
import type { CSSProperties, FormEvent, ReactElement } from 'react'
import type { Context } from '@deepseek-ai/cordis'
import { Switch } from '@deepseek-ai/dsh-client-ui-primitives'
import type { ObservableSnapshot } from '@deepseek-ai/dsh-client-store'
import type {} from '@deepseek-ai/dsh-client-ui-settings/client'
import type {} from '@deepseek-ai/dsh-client-locale/client'
import {
  AutoDetectRadarIcon,
  LivingMindBrainIcon,
  LivingMindToolIcon,
  MemorizeSparkIcon,
  SleepStudyMoonIcon,
  VaultPinboardIcon,
  toolDisplayLabel,
} from './icons.tsx'
import {
  LM_REMOTE_CONTRIBUTION,
  type LivingMindActionResultWire,
  type LivingMindHubWire,
  type LivingMindLobeWire,
} from './wire.ts'

const NS = 'settings.livingMind'
const PANEL_ID = 'living-mind'
const ACCENT = '#4D6BFE'

const en = {
  'lm.title': 'Living Mind',
  'lm.sidebar': 'Living Mind',
  'lm.description': 'Neural cartridge memory (lobes), 100% lossless HippoRAG 2 Vault, and auto-learning sleep daemon.',
} as const

type LMLocaleKey = keyof typeof en
declare module '@deepseek-ai/dsh-client-ui-slots' {
  interface LocaleNamespaceMap {
    'settings.livingMind': LMLocaleKey
  }
}

interface SnapshotStore<T> {
  getSnapshot(): T
  subscribe(listener: () => void): () => void
  set(value: T): void
}

function createSnapshotStore<T>(initial: T): SnapshotStore<T> {
  let snap = initial
  const listeners = new Set<() => void>()
  return {
    getSnapshot: () => snap,
    subscribe: (l) => {
      listeners.add(l)
      return () => { listeners.delete(l) }
    },
    set: (v) => {
      snap = v
      for (const l of listeners) l()
    },
  }
}

function useStore<T>(store: SnapshotStore<T>): T {
  const [val, setVal] = useState<T>(() => store.getSnapshot())
  useEffect(() => {
    setVal(store.getSnapshot())
    return store.subscribe(() => setVal(store.getSnapshot()))
  }, [store])
  return val
}

interface LivingMindUIActions {
  readonly refresh: () => Promise<void>
  readonly setSettings: (autoMemorize: boolean, autoSleepStudy: boolean) => Promise<string | null>
  readonly updateLobe: (lobeId: string, patch: Record<string, unknown>) => Promise<string | null>
  readonly deleteLobe: (lobeId: string) => Promise<string | null>
  readonly studyLobe: (lobeId: string) => Promise<string | null>
  readonly memorize: (title: string, content: string, filePath: string, domain: string, runNow: boolean) => Promise<string | null>
  readonly searchVault: (query: string) => Promise<{ ok: boolean; hits: Array<{ book_title: string; chapter_title: string; text: string; match_sources?: string[] }>; elapsed_ms: number; error?: string }>
  readonly runSleep: () => Promise<string | null>
  readonly openHub: () => void
}

const DOMAIN_LABELS: Record<string, string> = {
  all: 'All Cartridges',
  knowledge_engineering: 'Books & Bible',
  academic_college: 'College Academics',
  gaming_aaa: 'Gaming & 3D AAA',
  critical_thinking: 'Critical Thinking & Chess',
  custom_memory: 'Auto-Learned & Custom',
}

function domainBadgeStyle(domain: string): CSSProperties {
  const map: Record<string, { bg: string; fg: string }> = {
    knowledge_engineering: { bg: 'rgba(77, 107, 254, 0.12)', fg: '#4D6BFE' },
    academic_college: { bg: 'rgba(16, 185, 129, 0.12)', fg: '#059669' },
    gaming_aaa: { bg: 'rgba(245, 158, 11, 0.14)', fg: '#D97706' },
    critical_thinking: { bg: 'rgba(139, 92, 246, 0.12)', fg: '#7C3AED' },
    custom_memory: { bg: 'rgba(100, 116, 139, 0.14)', fg: '#475569' },
  }
  const c = map[domain] ?? map.custom_memory
  return {
    display: 'inline-flex',
    alignItems: 'center',
    padding: '2px 7px',
    borderRadius: 999,
    fontSize: 11,
    fontWeight: 600,
    background: c.bg,
    color: c.fg,
    whiteSpace: 'nowrap',
  }
}

/* ─── 1. Left Sidebar Icon ───────────────────────────────────────────────── */
function LivingMindSidebarIcon({ hubStore }: { hubStore: SnapshotStore<LivingMindHubWire | null> }): ReactElement {
  const hub = useStore(hubStore)
  const active = hub?.connected && (hub.autoMemorize || hub.workerRunning)
  return (
    <span
      data-dsh-plugin="dsh-living-mind"
      data-dsh-part="sidebar-icon"
      style={{ position: 'relative', display: 'inline-flex', alignItems: 'center', justifyContent: 'center' }}
    >
      <LivingMindBrainIcon size={17} />
      {active && (
        <span
          style={{
            position: 'absolute',
            top: -1,
            right: -2,
            width: 6,
            height: 6,
            borderRadius: '50%',
            background: hub?.workerRunning ? '#F59E0B' : ACCENT,
          }}
        />
      )}
    </span>
  )
}

interface LiveTraceSummary {
  trace_id?: string
  timestamp?: string
  query?: string
  rag_mode?: string
  router?: {
    route_ms?: number
    execution_mode?: string
    mode_reason?: string
  }
  adapters_pulled?: Array<{
    lobe_id?: string
    title?: string
    weight?: number
    size_mb?: number
    format?: string
  }>
  gpu_swap?: {
    swap_ms?: number
  }
  vault_audit?: {
    passages_read?: number
    status?: string
  }
  generation?: {
    tokens?: number
    tok_per_s?: number
    elapsed_s?: number
  }
}

/* ─── 2. Full Living Mind Hub Page (`main`, key `living-mind`) ───────────── */
function LivingMindHubPage({
  hubStore,
  actions,
}: {
  hubStore: SnapshotStore<LivingMindHubWire | null>
  actions: LivingMindUIActions
}): ReactElement {
  const hub = useStore(hubStore)
  const [activeTab, setActiveTab] = useState<'recent' | 'summaries' | 'adapters'>('recent')
  const [expandedTraceId, setExpandedTraceId] = useState<string | null>(null)
  const [domainFilter, setDomainFilter] = useState<string>('all')
  const [queryFilter, setQueryFilter] = useState('')
  const [editingId, setEditingId] = useState<string | null>(null)
  const [editName, setEditName] = useState('')
  const [busyMsg, setBusyMsg] = useState<string | null>(null)
  const [showMemorize, setShowMemorize] = useState(false)
  const [showVaultSearch, setShowVaultSearch] = useState(false)

  // Instant Memorizer state
  const [memTitle, setMemTitle] = useState('')
  const [memContent, setMemContent] = useState('')
  const [memPath, setMemPath] = useState('')
  const [memDomain, setMemDomain] = useState('custom_memory')

  // Live Vault Search state
  const [vaultQ, setVaultQ] = useState('')
  const [vaultHits, setVaultHits] = useState<Array<{ book_title: string; chapter_title: string; text: string; match_sources?: string[] }>>([])
  const [vaultMs, setVaultMs] = useState<number | null>(null)

  useEffect(() => {
    void actions.refresh()
  }, [actions])

  const lobes = hub?.lobes ?? []
  const filteredLobes = lobes.filter((l) => {
    if (domainFilter !== 'all' && l.domain !== domainFilter) return false
    if (queryFilter.trim() !== '') {
      const q = queryFilter.trim().toLowerCase()
      return l.name.toLowerCase().includes(q) || l.lobe_id.toLowerCase().includes(q) || l.domain.toLowerCase().includes(q)
    }
    return true
  })

  let benchmarks: Record<string, unknown> = {}
  try { benchmarks = JSON.parse(hub?.benchmarksJson || '{}') } catch { benchmarks = {} }
  const recentTraces = Array.isArray(benchmarks.recent_traces) ? (benchmarks.recent_traces as LiveTraceSummary[]) : []
  const bibleBench = benchmarks.bible as { before_pct?: number; after_shards_pct?: number; after_master_pct?: number } | null | undefined
  const academicBench = benchmarks.academic as Record<string, { before_base?: { acc_pct?: number }; after_pure_cartridge?: { acc_pct?: number }; after_full_system?: { acc_pct?: number } }> | null | undefined

  const handleMemorize = async (e: FormEvent, runNow: boolean) => {
    e.preventDefault()
    if (!memContent.trim() && !memPath.trim()) {
      setBusyMsg('Enter text to memorize or a local .txt/.md/.pdf file path.')
      return
    }
    setBusyMsg('Memorizing into Lossless Vault...')
    const err = await actions.memorize(memTitle.trim(), memContent.trim(), memPath.trim(), memDomain, runNow)
    if (err) {
      setBusyMsg(`Error: ${err}`)
    } else {
      setBusyMsg(runNow ? 'Memorized & started One-Model GPU Sleep Study!' : 'Memorized into Lossless Vault & queued for Sleep Study!')
      setMemTitle('')
      setMemContent('')
      setMemPath('')
      setShowMemorize(false)
    }
  }

  const handleVaultSearch = async (e: FormEvent) => {
    e.preventDefault()
    if (!vaultQ.trim()) return
    const res = await actions.searchVault(vaultQ.trim())
    if (res.ok) {
      setVaultHits(res.hits)
      setVaultMs(res.elapsed_ms)
    } else {
      setBusyMsg(`Search error: ${res.error ?? 'offline'}`)
    }
  }

  // Dark/light adaptive translucent surfaces — NEVER white-on-white in dark mode!
  const card: CSSProperties = {
    background: 'rgba(148, 163, 184, 0.07)',
    border: '1px solid rgba(148, 163, 184, 0.18)',
    borderRadius: 12,
    padding: '14px 16px',
  }

  const rowSurface: CSSProperties = {
    background: 'rgba(148, 163, 184, 0.05)',
    border: '1px solid rgba(148, 163, 184, 0.15)',
    borderRadius: 10,
    padding: '11px 14px',
  }

  const inputStyle: CSSProperties = {
    padding: '7px 11px',
    borderRadius: 8,
    border: '1px solid rgba(148, 163, 184, 0.28)',
    background: 'rgba(148, 163, 184, 0.08)',
    color: 'inherit',
    fontSize: 12,
    outline: 'none',
  }

  const btn: CSSProperties = {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 6,
    padding: '6px 11px',
    borderRadius: 8,
    border: '1px solid rgba(148, 163, 184, 0.26)',
    background: 'rgba(148, 163, 184, 0.10)',
    color: 'inherit',
    fontSize: 12,
    fontWeight: 500,
    cursor: 'pointer',
  }

  const primaryBtn: CSSProperties = {
    ...btn,
    background: ACCENT,
    borderColor: ACCENT,
    color: '#FFFFFF',
  }

  const mutedText: CSSProperties = {
    opacity: 0.68,
  }

  const modeLabel = (m?: string): string => {
    if (m === 'base_only') return 'Base Model (0 LoRAs)'
    if (m === 'single_full') return 'Single LoRA @ 1.0'
    if (m === 'multiphase_sequential') return 'Sequential 1.0'
    if (m === 'skill_rank_stack') return 'Multi-LoRA Stack'
    return m || 'Auto'
  }

  const tabBtn = (active: boolean): CSSProperties => ({
    padding: '7px 14px',
    borderRadius: 8,
    border: active ? `1px solid ${ACCENT}` : '1px solid transparent',
    background: active ? 'rgba(77, 107, 254, 0.16)' : 'transparent',
    color: active ? '#8198FF' : 'inherit',
    fontSize: 13,
    fontWeight: active ? 600 : 500,
    cursor: 'pointer',
    opacity: active ? 1 : 0.78,
  })

  return (
    <div
      data-dsh-plugin="dsh-living-mind"
      style={{
        height: '100%',
        overflowY: 'auto',
        padding: '22px 26px 40px',
        color: 'inherit',
        fontFamily: 'inherit',
        maxWidth: 980,
        margin: '0 auto',
        boxSizing: 'border-box',
      }}
    >
      {/* Clean Header */}
      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 12, marginBottom: 16 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <div style={{ width: 38, height: 38, borderRadius: 10, background: 'rgba(77, 107, 254, 0.16)', color: '#7B93FF', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
            <LivingMindBrainIcon size={21} />
          </div>
          <div>
            <div style={{ fontSize: 19, fontWeight: 700, letterSpacing: -0.3 }}>Living Mind</div>
            <div style={{ fontSize: 12, ...mutedText }}>
              {hub?.connected
                ? `Online · ${hub.sealedLobes} LoRA adapters ready · 0.0 GB idle GPU`
                : (hub?.note ?? 'Connecting to Living Mind Bridge (127.0.0.1:8788)...')}
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <button type="button" style={btn} onClick={() => void actions.refresh()}>Refresh</button>
          <button
            type="button"
            style={primaryBtn}
            onClick={async () => {
              setBusyMsg('Starting safe One-Model GPU Sleep Study worker...')
              const err = await actions.runSleep()
              setBusyMsg(err ? `Error: ${err}` : 'Sleep Study worker triggered.')
            }}
          >
            <SleepStudyMoonIcon size={14} />
            {hub?.workerRunning ? 'Studying…' : 'Sleep Study'}
          </button>
        </div>
      </div>

      {/* Simple 3-Tab Switcher */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 16, paddingBottom: 12, borderBottom: '1px solid rgba(148, 163, 184, 0.16)' }}>
        <button type="button" style={tabBtn(activeTab === 'recent')} onClick={() => setActiveTab('recent')}>
          Recent Activity
        </button>
        <button type="button" style={tabBtn(activeTab === 'summaries')} onClick={() => setActiveTab('summaries')}>
          Summaries
        </button>
        <button type="button" style={tabBtn(activeTab === 'adapters')} onClick={() => setActiveTab('adapters')}>
          Adapters ({hub?.sealedLobes ?? 0})
        </button>
      </div>

      {busyMsg && (
        <div style={{ ...card, marginBottom: 14, padding: '9px 13px', fontSize: 12, borderColor: 'rgba(77,107,254,0.45)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span>{busyMsg}</span>
          <button type="button" onClick={() => setBusyMsg(null)} style={{ background: 'none', border: 'none', cursor: 'pointer', fontSize: 12, color: 'inherit' }}>✕</button>
        </div>
      )}

      {/* ─── TAB 1: RECENT ACTIVITY (Default — What Activated + Summaries) ─── */}
      {activeTab === 'recent' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* Live Model Activations */}
          <div style={card}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <div style={{ fontSize: 14, fontWeight: 700 }}>Recent Activations</div>
              <span style={{ fontSize: 11, ...mutedText }}>Click any item to inspect full details</span>
            </div>

            {recentTraces.length === 0 ? (
              <div style={{ fontSize: 12, ...mutedText, padding: '8px 0' }}>
                Send a message in chat and every LoRA activation, weight, swap time, and RAG check will appear here live.
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {recentTraces.slice(0, 15).map((tr, idx) => {
                  const tid = tr.trace_id || String(idx)
                  const expanded = expandedTraceId === tid
                  const pulled = tr.adapters_pulled ?? []
                  const isPureWeights = (tr.vault_audit?.passages_read ?? 0) === 0 && tr.rag_mode !== 'weights_plus_vault'
                  const cleanQuery = (tr.query || '(prompt)').replace(/^\[(?:gateway|bench):[^\]]+\]\s*/, '')
                  return (
                    <div
                      key={tid}
                      onClick={() => setExpandedTraceId(expanded ? null : tid)}
                      style={{
                        ...rowSurface,
                        cursor: 'pointer',
                        borderColor: expanded ? 'rgba(77, 107, 254, 0.5)' : 'rgba(148, 163, 184, 0.15)',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 10 }}>
                        <div style={{ fontSize: 13, fontWeight: 600, lineHeight: 1.35, flex: 1 }}>
                          {cleanQuery.length > 120 ? `${cleanQuery.slice(0, 120)}…` : cleanQuery}
                        </div>
                        <span style={{ fontSize: 11, fontFamily: 'ui-monospace, monospace', whiteSpace: 'nowrap', ...mutedText }}>
                          {tr.timestamp ? tr.timestamp.slice(11, 19) : ''}
                        </span>
                      </div>

                      {/* Activated LoRA Pills */}
                      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 6, marginTop: 8 }}>
                        {pulled.length === 0 ? (
                          <span style={{ padding: '2px 8px', borderRadius: 999, fontSize: 11, fontWeight: 600, background: 'rgba(148, 163, 184, 0.16)' }}>
                            Base Model (0 LoRAs)
                          </span>
                        ) : (
                          pulled.map((a, i) => (
                            <span
                              key={`${a.lobe_id}-${i}`}
                              style={{
                                padding: '2px 9px',
                                borderRadius: 999,
                                fontSize: 11,
                                fontWeight: 600,
                                background: 'rgba(77, 107, 254, 0.18)',
                                color: '#8EA4FF',
                              }}
                            >
                              {a.lobe_id} @ {a.weight ?? 1.0}
                            </span>
                          ))
                        )}

                        <span
                          style={{
                            padding: '2px 8px',
                            borderRadius: 999,
                            fontSize: 11,
                            fontWeight: 600,
                            background: isPureWeights ? 'rgba(16, 185, 129, 0.15)' : 'rgba(245, 158, 11, 0.15)',
                            color: isPureWeights ? '#34D399' : '#FBBF24',
                          }}
                        >
                          {isPureWeights ? '0% RAG · Weights Only' : `Vault: ${tr.vault_audit?.passages_read ?? 0} hits`}
                        </span>

                        <span style={{ fontSize: 11, ...mutedText }}>
                          {modeLabel(tr.router?.execution_mode)}
                          {tr.gpu_swap?.swap_ms != null ? ` · swap ${tr.gpu_swap.swap_ms} ms` : ''}
                          {tr.generation?.tok_per_s ? ` · ${tr.generation.tok_per_s} tok/s` : ''}
                        </span>
                      </div>

                      {expanded && (
                        <div style={{ marginTop: 10, paddingTop: 10, borderTop: '1px solid rgba(148, 163, 184, 0.14)', fontSize: 12, display: 'flex', flexDirection: 'column', gap: 5 }}>
                          <div><strong>Routing:</strong> {tr.router?.mode_reason || modeLabel(tr.router?.execution_mode)} {tr.router?.route_ms != null ? `(${tr.router.route_ms} ms)` : ''}</div>
                          <div><strong>Vault Audit:</strong> {tr.vault_audit?.status || (isPureWeights ? '0 passages read (pure weights)' : 'Vault read')}</div>
                          {pulled.length > 0 && (
                            <div>
                              <strong>Adapters loaded:</strong>{' '}
                              {pulled.map((a) => `${a.title || a.lobe_id} (${a.size_mb ?? '?'} MB ${a.format || ''})`).join(', ')}
                            </div>
                          )}
                          {tr.generation?.tokens ? (
                            <div><strong>Generation:</strong> {tr.generation.tokens} tokens in {tr.generation.elapsed_s ?? '?'}s ({tr.generation.tok_per_s ?? '?'} tok/s)</div>
                          ) : null}
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>
            )}
          </div>

          {/* Recent Tool Events (Route / Vault / Verify / Memorize) */}
          <div style={card}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 14, fontWeight: 700, marginBottom: 10 }}>
              <AutoDetectRadarIcon size={15} />
              Recent Tool Calls ({hub?.recentTools.length ?? 0})
            </div>
            {(hub?.recentTools ?? []).length === 0 ? (
              <div style={{ fontSize: 12, ...mutedText }}>
                Router checks, vault lookups, and quote verifications will appear here.
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {(hub?.recentTools ?? []).slice(0, 12).map((ev) => (
                  <div
                    key={`${ev.id}-${ev.tool}`}
                    style={{
                      ...rowSurface,
                      padding: '8px 11px',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 4,
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, fontSize: 12 }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 7, minWidth: 0 }}>
                        <span style={{ color: '#8EA4FF', display: 'inline-flex' }}>
                          <LivingMindToolIcon kind={ev.iconKind || ev.tool} size={14} />
                        </span>
                        <strong>{toolDisplayLabel(ev.tool)}</strong>
                        <span style={{ ...mutedText, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{ev.summary}</span>
                      </div>
                      <span style={{ fontSize: 11, fontFamily: 'ui-monospace, monospace', whiteSpace: 'nowrap', ...mutedText }}>
                        {ev.ms > 0 ? `${ev.ms} ms` : 'ok'}
                      </span>
                    </div>
                    {ev.detail && (
                      <div style={{ fontSize: 11, ...mutedText, paddingLeft: 21 }}>
                        “{ev.detail}”
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* ─── TAB 2: SUMMARIES (Clean High-Level Overview) ─── */}
      {activeTab === 'summaries' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 10 }}>
            <div style={card}>
              <div style={{ fontSize: 11, ...mutedText }}>Sealed LoRA Adapters</div>
              <div style={{ fontSize: 22, fontWeight: 700, marginTop: 3 }}>
                {hub?.sealedLobes ?? 0} <span style={{ fontSize: 12, fontWeight: 500, ...mutedText }}>/ {hub?.totalLobes ?? 0}</span>
              </div>
              <div style={{ fontSize: 11, ...mutedText }}>{hub?.totalLobeMb ?? 0} MB on SSD · {hub?.pinnedLobes ?? 0} pinned</div>
            </div>
            <div style={card}>
              <div style={{ fontSize: 11, ...mutedText }}>Lossless Exact Vault</div>
              <div style={{ fontSize: 22, fontWeight: 700, marginTop: 3 }}>{(hub?.totalVaultWords ?? 0).toLocaleString()}</div>
              <div style={{ fontSize: 11, ...mutedText }}>{(hub?.totalVaultPassages ?? 0).toLocaleString()} passages indexed</div>
            </div>
            <div style={card}>
              <div style={{ fontSize: 11, ...mutedText }}>Idle GPU Memory</div>
              <div style={{ fontSize: 22, fontWeight: 700, marginTop: 3, color: '#34D399' }}>0.0 GB</div>
              <div style={{ fontSize: 11, ...mutedText }}>Sleeping adapters use 0 RAM</div>
            </div>
            <div style={card}>
              <div style={{ fontSize: 11, ...mutedText, marginBottom: 6 }}>Auto-Learn Controls</div>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
                <span style={{ fontSize: 12, fontWeight: 500 }}>Auto-Memorize</span>
                <Switch
                  label="Auto-Memorize"
                  checked={hub?.autoMemorize !== false}
                  onChange={(v) => void actions.setSettings(v, hub?.autoSleepStudy !== false)}
                />
              </div>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <span style={{ fontSize: 12, fontWeight: 500 }}>Auto-Sleep ({hub?.pendingSleepJobs ?? 0} queued)</span>
                <Switch
                  label="Auto-Sleep Study"
                  checked={hub?.autoSleepStudy !== false}
                  onChange={(v) => void actions.setSettings(hub?.autoMemorize !== false, v)}
                />
              </div>
            </div>
          </div>

          {(bibleBench || academicBench) && (
            <div style={card}>
              <div style={{ fontSize: 14, fontWeight: 700, marginBottom: 10 }}>Verified Closed-Book Mastery (0% RAG)</div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 8 }}>
                {bibleBench && (
                  <div style={rowSurface}>
                    <div style={{ fontSize: 12, fontWeight: 600 }}>66-Book KJV Bible</div>
                    <div style={{ fontSize: 13, marginTop: 4 }}>
                      {bibleBench.before_pct}% → <strong style={{ color: '#34D399' }}>{bibleBench.after_shards_pct}%</strong> <span style={{ fontSize: 11, ...mutedText }}>(6 shards)</span>
                    </div>
                  </div>
                )}
                {academicBench && Object.entries(academicBench).map(([subj, rec]) => (
                  <div key={subj} style={rowSurface}>
                    <div style={{ fontSize: 12, fontWeight: 600 }}>College {subj.charAt(0).toUpperCase() + subj.slice(1)}</div>
                    <div style={{ fontSize: 13, marginTop: 4 }}>
                      {rec.before_base?.acc_pct ?? '…'}% → <strong style={{ color: '#34D399' }}>{rec.after_pure_cartridge?.acc_pct ?? '…'}%</strong> <span style={{ fontSize: 11, ...mutedText }}>(LoRA only)</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* ─── TAB 3: ADAPTERS (Clean Searchable List + Collapsible Tools) ─── */}
      {activeTab === 'adapters' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {/* Quick Action Bar */}
          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
            <div style={{ display: 'flex', gap: 8 }}>
              <button type="button" style={showMemorize ? primaryBtn : btn} onClick={() => setShowMemorize(!showMemorize)}>
                <MemorizeSparkIcon size={14} />
                {showMemorize ? 'Hide Memorize' : '+ Memorize Book / Note'}
              </button>
              <button type="button" style={showVaultSearch ? primaryBtn : btn} onClick={() => setShowVaultSearch(!showVaultSearch)}>
                <VaultPinboardIcon size={14} />
                {showVaultSearch ? 'Hide Vault Search' : 'Search Vault'}
              </button>
            </div>
            <input
              value={queryFilter}
              onChange={(e) => setQueryFilter(e.target.value)}
              placeholder="Search adapters..."
              style={{ ...inputStyle, minWidth: 210 }}
            />
          </div>

          {showMemorize && (
            <div style={card}>
              <div style={{ fontSize: 13, fontWeight: 700, marginBottom: 8 }}>Add Book or Note to Memory</div>
              <form onSubmit={(e) => void handleMemorize(e, false)} style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <input value={memTitle} onChange={(e) => setMemTitle(e.target.value)} placeholder="Title (e.g. Organic Chemistry Notes)" style={inputStyle} />
                <input value={memPath} onChange={(e) => setMemPath(e.target.value)} placeholder="Optional local file path (.txt / .md / .pdf)" style={inputStyle} />
                <textarea rows={3} value={memContent} onChange={(e) => setMemContent(e.target.value)} placeholder="Or paste notes / book text directly..." style={{ ...inputStyle, fontFamily: 'inherit' }} />
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <select value={memDomain} onChange={(e) => setMemDomain(e.target.value)} style={inputStyle}>
                    <option value="custom_memory">Auto-Learned &amp; Custom</option>
                    <option value="knowledge_engineering">Books &amp; Bible</option>
                    <option value="academic_college">College Academics</option>
                    <option value="gaming_aaa">Gaming &amp; 3D AAA</option>
                    <option value="critical_thinking">Critical Thinking</option>
                  </select>
                  <button type="submit" style={btn}>Save &amp; Queue</button>
                  <button type="button" style={primaryBtn} onClick={(e) => void handleMemorize(e, true)}>Memorize &amp; Train Now</button>
                </div>
              </form>
            </div>
          )}

          {showVaultSearch && (
            <div style={card}>
              <div style={{ fontSize: 13, fontWeight: 700, marginBottom: 8 }}>Search Lossless Vault</div>
              <form onSubmit={(e) => void handleVaultSearch(e)} style={{ display: 'flex', gap: 6, marginBottom: 8 }}>
                <input value={vaultQ} onChange={(e) => setVaultQ(e.target.value)} placeholder="Search exact quotes, verses, or formulas..." style={{ ...inputStyle, flex: 1 }} />
                <button type="submit" style={primaryBtn}>Search</button>
              </form>
              {vaultMs !== null && <div style={{ fontSize: 11, ...mutedText, marginBottom: 6 }}>{vaultHits.length} hit(s) in {vaultMs} ms</div>}
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 220, overflowY: 'auto' }}>
                {vaultHits.map((h, i) => (
                  <div key={i} style={{ ...rowSurface, padding: '8px 10px', fontSize: 12 }}>
                    <div style={{ fontWeight: 600, marginBottom: 2 }}>{h.book_title} · {h.chapter_title}</div>
                    <div style={mutedText}>{h.text.slice(0, 220)}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Category Filter Pills */}
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {Object.entries(DOMAIN_LABELS).map(([k, label]) => (
              <button
                key={k}
                type="button"
                onClick={() => setDomainFilter(k)}
                style={{
                  ...btn,
                  fontSize: 11,
                  padding: '4px 10px',
                  ...(domainFilter === k ? { background: ACCENT, borderColor: ACCENT, color: '#FFFFFF' } : {}),
                }}
              >
                {label.replace('Cartridges', 'Adapters')}
              </button>
            ))}
          </div>

          {/* Clean Adapter List */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {filteredLobes.length === 0 && (
              <div style={{ fontSize: 12, ...mutedText, padding: '12px 0' }}>No adapters match this filter.</div>
            )}
            {filteredLobes.map((lobe: LivingMindLobeWire) => (
              <div
                key={lobe.lobe_id}
                style={{
                  ...rowSurface,
                  display: 'flex',
                  flexWrap: 'wrap',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: 10,
                  borderColor: lobe.pinned ? ACCENT : 'rgba(148, 163, 184, 0.16)',
                  opacity: lobe.enabled ? 1 : 0.55,
                }}
              >
                <div style={{ minWidth: 220, flex: 1 }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 6 }}>
                    {editingId === lobe.lobe_id ? (
                      <form
                        onSubmit={async (e) => {
                          e.preventDefault()
                          await actions.updateLobe(lobe.lobe_id, { name: editName })
                          setEditingId(null)
                        }}
                        style={{ display: 'inline-flex', gap: 4 }}
                      >
                        <input value={editName} onChange={(e) => setEditName(e.target.value)} style={{ ...inputStyle, padding: '2px 6px' }} />
                        <button type="submit" style={{ ...primaryBtn, padding: '2px 8px', fontSize: 11 }}>Save</button>
                        <button type="button" onClick={() => setEditingId(null)} style={{ ...btn, padding: '2px 6px', fontSize: 11 }}>Cancel</button>
                      </form>
                    ) : (
                      <strong style={{ fontSize: 13 }}>{lobe.name}</strong>
                    )}
                    <span style={domainBadgeStyle(lobe.domain)}>{DOMAIN_LABELS[lobe.domain] ?? lobe.domain}</span>
                    {lobe.pinned && <span style={{ ...domainBadgeStyle('knowledge_engineering'), background: ACCENT, color: '#FFF' }}>PINNED</span>}
                    {!lobe.enabled && <span style={domainBadgeStyle('custom_memory')}>DISABLED</span>}
                  </div>
                  <div style={{ fontSize: 11, ...mutedText, marginTop: 3, fontFamily: 'ui-monospace, monospace' }}>
                    {lobe.lobe_id} · {lobe.sealed ? `${lobe.size_mb} MB (r=${lobe.rank ?? '?'})` : 'Vault Only'}
                    {lobe.word_count > 0 ? ` · ${lobe.word_count.toLocaleString()} words` : ''}
                    {lobe.mastery_post !== null ? ` · Mastery: ${Math.round((lobe.mastery_pre ?? 0) * 100)}% → ${Math.round(lobe.mastery_post * 100)}%` : ''}
                  </div>
                </div>

                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                  <button type="button" style={lobe.pinned ? primaryBtn : btn} onClick={() => void actions.updateLobe(lobe.lobe_id, { pinned: !lobe.pinned })}>
                    {lobe.pinned ? 'Unpin' : 'Pin'}
                  </button>
                  <button type="button" style={btn} onClick={() => void actions.updateLobe(lobe.lobe_id, { enabled: !lobe.enabled })}>
                    {lobe.enabled ? 'Disable' : 'Enable'}
                  </button>
                  <button type="button" style={btn} onClick={() => { setEditingId(lobe.lobe_id); setEditName(lobe.name) }}>
                    Rename
                  </button>
                  <button type="button" style={{ ...btn, color: '#F87171', borderColor: 'rgba(248,113,113,0.32)' }} onClick={() => void actions.deleteLobe(lobe.lobe_id)}>
                    Delete
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

/* ─── 3. Inline Chat Turn-Tail Strip (Unique Tool Icons Right in Chat!) ──── */
function LivingMindTurnTail({
  hubStore,
  actions,
}: {
  hubStore: SnapshotStore<LivingMindHubWire | null>
  actions: LivingMindUIActions
}): ReactElement | null {
  const hub = useStore(hubStore)
  const recent = (hub?.recentTools ?? []).slice(0, 3)
  if (!hub?.connected || recent.length === 0) return null
  return (
    <div
      data-dsh-plugin="dsh-living-mind"
      style={{
        display: 'flex',
        flexWrap: 'wrap',
        alignItems: 'center',
        gap: 6,
        marginTop: 6,
        fontSize: 11,
        color: 'var(--dsw-alias-label-secondary, #64748B)',
      }}
    >
      {recent.map((ev) => (
        <button
          key={`${ev.id}-${ev.tool}`}
          type="button"
          onClick={() => actions.openHub()}
          title={`${ev.tool}: ${ev.summary}`}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 5,
            padding: '2px 8px',
            borderRadius: 999,
            border: '1px solid var(--dsw-alias-border-l2, rgba(15,17,21,0.12))',
            background: 'var(--dsw-alias-bg-layer, rgba(15,17,21,0.025))',
            color: 'inherit',
            fontSize: 11,
            cursor: 'pointer',
          }}
        >
          <span style={{ color: ACCENT, display: 'inline-flex' }}>
            <LivingMindToolIcon kind={ev.iconKind || ev.tool} size={12} />
          </span>
          <span>{toolDisplayLabel(ev.tool)}</span>
          {ev.lobes.length > 0 && <span style={{ opacity: 0.75 }}>· {ev.lobes[0]}</span>}
          {ev.ms > 0 && <span style={{ fontFamily: 'ui-monospace, monospace', opacity: 0.7 }}>{ev.ms}ms</span>}
        </button>
      ))}
    </div>
  )
}

/* ─── 4. 1-Click Assistant Action ("Memorize into Living Mind") ─────────── */
function LivingMindSaveAction({ actions }: { actions: LivingMindUIActions }): ReactElement {
  const [saved, setSaved] = useState(false)
  const onSave = async (e: React.MouseEvent<HTMLButtonElement>) => {
    const container = e.currentTarget.closest('[data-message-role], article, [class*="message"]')
    const rawText = (container?.textContent ?? '').replace(/\s+/g, ' ').trim()
    if (rawText.length < 20) return
    const err = await actions.memorize(`Chat Note ${new Date().toLocaleTimeString()}`, rawText.slice(0, 3000), '', 'custom_memory', false)
    if (!err) {
      setSaved(true)
      window.setTimeout(() => setSaved(false), 2500)
    }
  }
  return (
    <button
      type="button"
      onClick={(e) => void onSave(e)}
      title="Memorize this answer into Living Mind"
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: 4,
        padding: '3px 7px',
        borderRadius: 6,
        border: 'none',
        background: 'transparent',
        color: saved ? '#059669' : 'var(--dsw-alias-label-secondary, #64748B)',
        fontSize: 11,
        cursor: 'pointer',
      }}
    >
      <MemorizeSparkIcon size={13} />
      <span>{saved ? 'Memorized' : 'Memorize'}</span>
    </button>
  )
}

/* ─── 5. Inline Composer Pill (`conversation.input.left`) ───────────────── */
function LivingMindComposerPill({
  hubStore,
  actions,
}: {
  hubStore: SnapshotStore<LivingMindHubWire | null>
  actions: LivingMindUIActions
}): ReactElement {
  const hub = useStore(hubStore)
  const [open, setOpen] = useState(false)
  const wrapRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (!open) return
    const onDown = (ev: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(ev.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', onDown)
    return () => document.removeEventListener('mousedown', onDown)
  }, [open])

  return (
    <div ref={wrapRef} data-dsh-plugin="dsh-living-mind" style={{ position: 'relative', display: 'inline-flex', alignItems: 'center' }}>
      <button
        type="button"
        onClick={() => { setOpen((v) => !v); void actions.refresh() }}
        style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: 6,
          height: 28,
          padding: '0 10px',
          borderRadius: 999,
          border: `1px solid ${hub?.autoMemorize ? 'rgba(77, 107, 254, 0.35)' : 'var(--dsw-alias-border-l2, rgba(15,17,21,0.14))'}`,
          background: hub?.autoMemorize ? 'rgba(77, 107, 254, 0.08)' : 'transparent',
          color: 'var(--dsw-alias-label-primary, #0F1115)',
          fontSize: 12,
          fontWeight: 500,
          cursor: 'pointer',
          whiteSpace: 'nowrap',
        }}
      >
        <span style={{ color: ACCENT, display: 'inline-flex' }}>
          <LivingMindBrainIcon size={14} />
        </span>
        <span>Living Mind</span>
        <span style={{ fontSize: 11, opacity: 0.72 }}>
          {hub?.connected ? `· ${hub.sealedLobes}` : '· offline'}
        </span>
      </button>

      {open && (
        <div
          style={{
            position: 'absolute',
            bottom: 36,
            left: 0,
            width: 280,
            padding: 12,
            borderRadius: 12,
            background: 'var(--dsw-alias-bg-page, #FFFFFF)',
            border: '1px solid var(--dsw-alias-border-l2, rgba(15,17,21,0.14))',
            boxShadow: '0 12px 32px rgba(15, 17, 21, 0.14)',
            zIndex: 60,
            fontSize: 12,
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <strong>Living Mind V3</strong>
            <span style={{ fontSize: 11, color: hub?.connected ? '#059669' : '#DC2626' }}>
              {hub?.connected ? `${hub.sealedLobes} lobes · 0 GB GPU` : 'Offline'}
            </span>
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
            <span>Auto-Memorize</span>
            <Switch label="Auto-Memorize" checked={hub?.autoMemorize !== false} onChange={(v) => void actions.setSettings(v, hub?.autoSleepStudy !== false)} />
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
            <span>Auto-Sleep Study</span>
            <Switch label="Auto-Sleep Study" checked={hub?.autoSleepStudy !== false} onChange={(v) => void actions.setSettings(hub?.autoMemorize !== false, v)} />
          </div>
          <button
            type="button"
            onClick={() => { setOpen(false); actions.openHub() }}
            style={{
              width: '100%',
              padding: '7px 10px',
              borderRadius: 8,
              border: 'none',
              background: ACCENT,
              color: '#FFFFFF',
              fontSize: 12,
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            Open Living Mind Hub
          </button>
        </div>
      )}
    </div>
  )
}

/* ─── 6. Settings > General Row ─────────────────────────────────────────── */
interface ConfigFormLike {
  getSnapshot(): { status: string; value?: Record<string, unknown>; writable?: boolean }
  subscribe(listener: () => void): () => void
  set(field: string, value: unknown): Promise<boolean>
}

interface ConfigFormsLike {
  get(entryId: string): ConfigFormLike | undefined
}

function unwrapCfgVal(v: unknown): unknown {
  if (v !== null && typeof v === 'object' && typeof (v as { get?: unknown }).get === 'function') {
    return unwrapCfgVal((v as { get: () => unknown }).get())
  }
  return v
}

function LivingMindSettingsRow({
  hubStore,
  enabledStore,
  setEnabled,
}: {
  hubStore: SnapshotStore<LivingMindHubWire | null>
  enabledStore: SnapshotStore<boolean>
  setEnabled: (next: boolean) => Promise<void>
}): ReactElement {
  const hub = useStore(hubStore)
  const enabled = useStore(enabledStore)
  const [err, setErr] = useState<string | null>(null)
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, padding: '10px 0' }}>
      <div>
        <div style={{ fontWeight: 600, fontSize: 13 }}>Living Mind V3 (Neural Cartridges &amp; Auto-Learn)</div>
        <div style={{ fontSize: 12, color: 'var(--dsw-alias-label-secondary, #64748B)' }}>
          {hub?.connected
            ? `${hub.sealedLobes} sealed cartridges (${hub.totalLobeMb} MB) · ${hub.totalVaultWords.toLocaleString()} lossless words · 0 GB GPU`
            : enabled
              ? 'CPU Bridge starting on demand (0 GB GPU RAM).'
              : 'Disabled — toggle on to enable Living Mind tools, Vault, and Hub.'}
        </div>
        {err && <div style={{ fontSize: 11, color: '#DC2626', marginTop: 3 }}>{err}</div>}
      </div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <Switch
          label="Enable Living Mind"
          checked={enabled}
          onChange={async (v) => {
            setErr(null)
            try {
              await setEnabled(v)
            } catch (e) {
              setErr(e instanceof Error ? e.message : 'Could not save setting')
            }
          }}
        />
      </div>
    </div>
  )
}

/* ─── Client Plugin Entrypoint ──────────────────────────────────────────── */
interface RemoteNamespace {
  hub(): Promise<{ ok: true; value: LivingMindHubWire } | { ok: false; error?: { message?: string } }>
  setSettings(a: boolean, b: boolean): Promise<{ ok: true; value: LivingMindActionResultWire } | { ok: false; error?: { message?: string } }>
  updateLobe(id: string, patchJson: string): Promise<{ ok: true; value: LivingMindActionResultWire } | { ok: false; error?: { message?: string } }>
  deleteLobe(id: string): Promise<{ ok: true; value: LivingMindActionResultWire } | { ok: false; error?: { message?: string } }>
  studyLobe(id: string): Promise<{ ok: true; value: LivingMindActionResultWire } | { ok: false; error?: { message?: string } }>
  memorize(t: string, c: string, fp: string, d: string, r: boolean): Promise<{ ok: true; value: LivingMindActionResultWire } | { ok: false; error?: { message?: string } }>
  searchVault(q: string): Promise<{ ok: true; value: LivingMindActionResultWire } | { ok: false; error?: { message?: string } }>
  runSleep(): Promise<{ ok: true; value: LivingMindActionResultWire } | { ok: false; error?: { message?: string } }>
}

export const name = 'living-mind-client'
export const inject: readonly string[] = ['slots', 'locale', 'remote']

export function apply(ctx: Context): void {
  const anyCtx = ctx as unknown as {
    get: (key: string) => unknown
    inject: (deps: readonly string[], fn: (sub: Record<string, unknown>) => void) => void
    locale?: { register?: (ns: string, data: Record<string, Record<string, string>>) => () => void }
    remote?: { $mount?: (c: typeof LM_REMOTE_CONTRIBUTION) => Promise<() => Promise<void>> }
    slots?: {
      inject: (slot: string, fn: () => (() => void) | void) => void
      register: (meta: Record<string, unknown>, comp: unknown) => () => void
    }
    effect: (fn: () => (() => void) | void, label?: string) => void
  }

  anyCtx.effect(() => anyCtx.locale?.register?.(NS, { en: { ...en } }), 'dsh-living-mind: locale')

  const hubStore = createSnapshotStore<LivingMindHubWire | null>(null)
  const enabledStore = createSnapshotStore<boolean>(true)
  let nsRef: RemoteNamespace | undefined
  let layoutRef: { selectPanel?: (id: string | null) => void } | undefined
  let formRef: ConfigFormLike | undefined

  const syncFormEnabled = (): void => {
    const snap = formRef?.getSnapshot()
    if (snap && snap.status === 'ready') {
      const val = unwrapCfgVal(snap.value?.enabled)
      enabledStore.set(typeof val === 'boolean' ? val : true)
    }
  }

  anyCtx.inject(['configForms'], (sub) => {
    const subEffect = (sub as { effect?: (fn: () => (() => void) | void, label?: string) => void }).effect
    subEffect?.(() => {
      const forms = sub.configForms as ConfigFormsLike | undefined
      formRef = forms?.get('living-mind')
      if (!formRef) return () => undefined
      syncFormEnabled()
      const unsub = formRef.subscribe(syncFormEnabled)
      return () => {
        unsub()
        formRef = undefined
      }
    }, 'dsh-living-mind: configForms')
  })

  anyCtx.inject(['layout'], (sub) => {
    const subEffect = (sub as { effect?: (fn: () => (() => void) | void, label?: string) => void }).effect
    subEffect?.(() => {
      layoutRef = sub.layout as { selectPanel?: (id: string | null) => void } | undefined
      return () => { layoutRef = undefined }
    }, 'dsh-living-mind: layout')
  })

  const refresh = async (): Promise<void> => {
    const ns = nsRef
    if (!ns) return
    try {
      const r = await ns.hub()
      if (r.ok) hubStore.set(r.value)
    } catch {
      // keep previous snapshot
    }
  }

  const setEnabled = async (next: boolean): Promise<void> => {
    const prev = enabledStore.getSnapshot()
    enabledStore.set(next)
    if (formRef) {
      const ok = await formRef.set('enabled', next)
      if (!ok) {
        enabledStore.set(prev)
        throw new Error('Host rejected setting change')
      }
    }
    if (next) void refresh()
  }

  // Properly await `ctx.remote.$mount(LM_REMOTE_CONTRIBUTION)` and resolve `ctx.get('remote.livingMind')`!
  anyCtx.effect(() => {
    let cancelled = false
    let unmount: (() => Promise<void>) | undefined
    let iv: number | undefined

    if (anyCtx.remote?.$mount) {
      void anyCtx.remote.$mount(LM_REMOTE_CONTRIBUTION).then(
        async (dispose) => {
          const mounted = (anyCtx.get('remote.livingMind') ?? anyCtx.get('remote.living-mind')) as RemoteNamespace | undefined
          if (cancelled || !mounted) {
            await dispose()
            return
          }
          nsRef = mounted
          unmount = dispose
          await refresh()
          if (!cancelled) {
            iv = window.setInterval(() => { void refresh() }, 5000)
          }
        },
        () => {
          // mount failed; leave hubStore null so pill shows offline
        },
      )
    }

    return () => {
      cancelled = true
      if (iv !== undefined) window.clearInterval(iv)
      nsRef = undefined
      if (unmount) void unmount()
    }
  }, 'dsh-living-mind: mount remote & poll hub')

  const runAction = async (fn: (ns: RemoteNamespace) => Promise<{ ok: true; value: LivingMindActionResultWire } | { ok: false; error?: { message?: string } }>): Promise<string | null> => {
    const ns = nsRef
    if (!ns) return 'Living Mind remote still connecting — try again in a second.'
    const res = await fn(ns)
    if (!res.ok) return res.error?.message ?? 'Request failed'
    await refresh()
    return res.value.ok ? null : res.value.message
  }

  const actions: LivingMindUIActions = {
    refresh,
    setSettings: (a, b) => runAction((ns) => ns.setSettings(a, b)),
    updateLobe: (id, patch) => runAction((ns) => ns.updateLobe(id, JSON.stringify(patch))),
    deleteLobe: (id) => runAction((ns) => ns.deleteLobe(id)),
    studyLobe: (id) => runAction((ns) => ns.studyLobe(id)),
    memorize: (t, c, fp, d, r) => runAction((ns) => ns.memorize(t, c, fp, d, r)),
    searchVault: async (q) => {
      const ns = nsRef
      if (!ns) return { ok: false, hits: [], elapsed_ms: 0, error: 'Remote still connecting' }
      const res = await ns.searchVault(q)
      if (!res.ok) return { ok: false, hits: [], elapsed_ms: 0, error: res.error?.message ?? 'Failed' }
      try {
        const parsed = JSON.parse(res.value.payloadJson) as { hits?: Array<{ book_title: string; chapter_title: string; text: string; match_sources?: string[] }>; elapsed_ms?: number }
        return { ok: true, hits: parsed.hits ?? [], elapsed_ms: parsed.elapsed_ms ?? 0 }
      } catch {
        return { ok: false, hits: [], elapsed_ms: 0, error: 'Parse error' }
      }
    },
    runSleep: () => runAction((ns) => ns.runSleep()),
    openHub: () => {
      if (layoutRef?.selectPanel) {
        layoutRef.selectPanel(PANEL_ID)
        return
      }
      const btn = document.querySelector('[data-dsh-plugin="dsh-living-mind"][data-dsh-part="sidebar-icon"]')?.closest('button, a, [role="button"]') as HTMLElement | null
      btn?.click()
    },
  }

  if (!anyCtx.slots) return

  anyCtx.slots.inject('settings.general.item', () => anyCtx.slots?.register({
    name: 'settings.general.item',
    id: 'living-mind',
    order: 42,
    locale: NS,
    inject: () => ({ hubStore, enabledStore, setEnabled }),
  }, LivingMindSettingsRow))

  anyCtx.slots.inject('conversation.input.left', () => anyCtx.slots?.register({
    name: 'conversation.input.left',
    id: 'living-mind',
    order: 32,
    locale: NS,
    inject: () => ({ hubStore, actions }),
  }, LivingMindComposerPill))

  anyCtx.slots.inject('conversation.chat.turnTail', () => anyCtx.slots?.register({
    name: 'conversation.chat.turnTail',
    id: 'dsh-living-mind/turn-tail',
    order: 95,
    locale: NS,
    inject: () => ({ hubStore, actions }),
  }, LivingMindTurnTail))

  anyCtx.slots.inject('conversation.chat.assistant-actions', () => anyCtx.slots?.register({
    name: 'conversation.chat.assistant-actions',
    id: 'living-mind-memorize',
    order: 92,
    locale: NS,
    inject: () => ({ actions }),
  }, LivingMindSaveAction))

  anyCtx.slots.inject('main', () => anyCtx.slots?.inject('sidebar.panellist', () => {
    const disposeMain = anyCtx.slots?.register({
      name: 'main',
      key: PANEL_ID,
      locale: NS,
      inject: () => ({ hubStore, actions }),
    }, LivingMindHubPage)
    const disposeSide = anyCtx.slots?.register({
      name: 'sidebar.panellist',
      id: PANEL_ID,
      order: 36,
      locale: NS,
      label: () => 'Living Mind',
      inject: () => ({ hubStore }),
    }, LivingMindSidebarIcon)
    return () => {
      if (typeof disposeSide === 'function') disposeSide()
      if (typeof disposeMain === 'function') disposeMain()
    }
  }))
}
