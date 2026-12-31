/**
 * Strict Typert wire contract for `living-mind/*` Remotes crossing host <-> browser UI.
 */
import type {
  InvocationDescriptor,
  InvocationParameterDescriptor,
  TypertCodec,
  TypertRemoteContribution,
  TypertSchema,
} from '@deepseek-ai/dsh-typert-protocol'

export const LM_REMOTE_PACKAGE = 'dsh-living-mind'

export interface LivingMindLobeWire {
  readonly lobe_id: string
  readonly name: string
  readonly domain: string
  readonly sealed: boolean
  readonly status: string
  readonly size_mb: number
  readonly rank: number | null
  readonly method: string
  readonly pinned: boolean
  readonly enabled: boolean
  readonly word_count: number
  readonly passage_count: number
  readonly mastery_pre: number | null
  readonly mastery_post: number | null
}

export interface LivingMindToolEventWire {
  readonly id: number
  readonly ts: number
  readonly tool: string
  readonly iconKind: string
  readonly summary: string
  readonly detail: string
  readonly ok: boolean
  readonly ms: number
  readonly lobes: readonly string[]
}

export interface LivingMindSleepJobWire {
  readonly id: number
  readonly kind: string
  readonly target_id: string
  readonly status: string
  readonly created_at: number
}

export interface LivingMindHubWire {
  readonly connected: boolean
  readonly enabled: boolean
  readonly autoMemorize: boolean
  readonly autoSleepStudy: boolean
  readonly workerRunning: boolean
  readonly gpuLeaseHolder: string | null
  readonly totalLobes: number
  readonly sealedLobes: number
  readonly pinnedLobes: number
  readonly totalLobeMb: number
  readonly totalVaultWords: number
  readonly totalVaultPassages: number
  readonly pendingSleepJobs: number
  readonly gpuOverheadGb: number
  readonly lobes: readonly LivingMindLobeWire[]
  readonly sleepJobs: readonly LivingMindSleepJobWire[]
  readonly recentTools: readonly LivingMindToolEventWire[]
  readonly benchmarksJson: string
  readonly note: string | null
}

export interface LivingMindActionResultWire {
  readonly ok: boolean
  readonly message: string
  readonly payloadJson: string
}

function rec(v: unknown, label: string): Record<string, unknown> {
  if (!v || typeof v !== 'object' || Array.isArray(v)) throw new TypeError(`${label}: object required`)
  return v as Record<string, unknown>
}
function str(o: Record<string, unknown>, k: string, fallback = ''): string {
  const v = o[k]
  return typeof v === 'string' ? v : fallback
}
function nstr(o: Record<string, unknown>, k: string): string | null {
  const v = o[k]
  return typeof v === 'string' ? v : null
}
function bool(o: Record<string, unknown>, k: string, fallback = false): boolean {
  const v = o[k]
  return typeof v === 'boolean' ? v : fallback
}
function num(o: Record<string, unknown>, k: string, fallback = 0): number {
  const v = o[k]
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback
}
function nnum(o: Record<string, unknown>, k: string): number | null {
  const v = o[k]
  return typeof v === 'number' && Number.isFinite(v) ? v : null
}
function strArr(o: Record<string, unknown>, k: string): string[] {
  const v = o[k]
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : []
}

export function parseHubWire(value: unknown): LivingMindHubWire {
  const s = rec(value, 'living-mind/hub')
  const lobesRaw = Array.isArray(s.lobes) ? s.lobes : []
  const jobsRaw = Array.isArray(s.sleepJobs) ? s.sleepJobs : []
  const toolsRaw = Array.isArray(s.recentTools) ? s.recentTools : []
  return {
    connected: bool(s, 'connected'),
    enabled: bool(s, 'enabled', true),
    autoMemorize: bool(s, 'autoMemorize', true),
    autoSleepStudy: bool(s, 'autoSleepStudy', true),
    workerRunning: bool(s, 'workerRunning', false),
    gpuLeaseHolder: nstr(s, 'gpuLeaseHolder'),
    totalLobes: num(s, 'totalLobes'),
    sealedLobes: num(s, 'sealedLobes'),
    pinnedLobes: num(s, 'pinnedLobes'),
    totalLobeMb: num(s, 'totalLobeMb'),
    totalVaultWords: num(s, 'totalVaultWords'),
    totalVaultPassages: num(s, 'totalVaultPassages'),
    pendingSleepJobs: num(s, 'pendingSleepJobs'),
    gpuOverheadGb: num(s, 'gpuOverheadGb'),
    lobes: lobesRaw.map((item) => {
      const o = rec(item, 'lobe')
      return {
        lobe_id: str(o, 'lobe_id'),
        name: str(o, 'name'),
        domain: str(o, 'domain', 'custom_memory'),
        sealed: bool(o, 'sealed'),
        status: str(o, 'status', 'vault_only'),
        size_mb: num(o, 'size_mb'),
        rank: nnum(o, 'rank'),
        method: str(o, 'method'),
        pinned: bool(o, 'pinned'),
        enabled: bool(o, 'enabled', true),
        word_count: num(o, 'word_count'),
        passage_count: num(o, 'passage_count'),
        mastery_pre: nnum(o, 'mastery_pre'),
        mastery_post: nnum(o, 'mastery_post'),
      }
    }),
    sleepJobs: jobsRaw.map((item) => {
      const o = rec(item, 'sleepJob')
      return {
        id: num(o, 'id'),
        kind: str(o, 'kind'),
        target_id: str(o, 'target_id'),
        status: str(o, 'status'),
        created_at: num(o, 'created_at'),
      }
    }),
    recentTools: toolsRaw.map((item) => {
      const o = rec(item, 'toolEvent')
      return {
        id: num(o, 'id'),
        ts: num(o, 'ts'),
        tool: str(o, 'tool'),
        iconKind: str(o, 'iconKind', 'route'),
        summary: str(o, 'summary'),
        detail: str(o, 'detail'),
        ok: bool(o, 'ok', true),
        ms: num(o, 'ms'),
        lobes: strArr(o, 'lobes'),
      }
    }),
    benchmarksJson: str(s, 'benchmarksJson', '{}'),
    note: nstr(s, 'note'),
  }
}

const hubSchema: TypertSchema<LivingMindHubWire> = { parse: parseHubWire }
const actionSchema: TypertSchema<LivingMindActionResultWire> = {
  parse: (v) => {
    const o = rec(v, 'actionResult')
    return { ok: bool(o, 'ok'), message: str(o, 'message'), payloadJson: str(o, 'payloadJson', '{}') }
  },
}
const strParam: TypertSchema<string> = {
  parse: (v) => (typeof v === 'string' ? v : ''),
}
const boolParam: TypertSchema<boolean> = {
  parse: (v) => Boolean(v),
}

function strictCodec<T>(typeSymbol: string, schema: TypertSchema<T>): TypertCodec {
  return { mode: 'strict', typeSymbol, create: () => schema }
}
function p(name: string, description: string, codec: TypertCodec): InvocationParameterDescriptor {
  return { name, wire: name, description, source: 'json', codec }
}

const mk = (method: string, params: InvocationParameterDescriptor[], result: TypertCodec): InvocationDescriptor => ({
  id: `${LM_REMOTE_PACKAGE}#living-mind/${method}`,
  service: 'livingMindRemote',
  namespace: 'living-mind',
  method,
  invocation: { kind: 'direct' },
  parameters: params,
  result,
})

const ACTION_CODEC = strictCodec(`${LM_REMOTE_PACKAGE}#ActionResult`, actionSchema)
const STR_CODEC = strictCodec(`${LM_REMOTE_PACKAGE}#Str`, strParam)
const BOOL_CODEC = strictCodec(`${LM_REMOTE_PACKAGE}#Bool`, boolParam)

export const LM_DESCRIPTORS: readonly InvocationDescriptor[] = [
  mk('hub', [], strictCodec(`${LM_REMOTE_PACKAGE}#HubWire`, hubSchema)),
  mk('setSettings', [p('autoMemorize', 'Auto-detect memorize triggers', BOOL_CODEC), p('autoSleepStudy', 'Auto-run sleep study', BOOL_CODEC)], ACTION_CODEC),
  mk('updateLobe', [p('lobeId', 'Lobe id', STR_CODEC), p('patchJson', 'JSON patch (pinned/enabled/name/domain)', STR_CODEC)], ACTION_CODEC),
  mk('deleteLobe', [p('lobeId', 'Lobe id to delete', STR_CODEC)], ACTION_CODEC),
  mk('studyLobe', [p('lobeId', 'Lobe id to study', STR_CODEC)], ACTION_CODEC),
  mk('memorize', [p('title', 'Title', STR_CODEC), p('content', 'Text content', STR_CODEC), p('filePath', 'Optional local file path', STR_CODEC), p('domain', 'Domain', STR_CODEC), p('runNow', 'Start GPU study now', BOOL_CODEC)], ACTION_CODEC),
  mk('searchVault', [p('query', 'Search query', STR_CODEC)], ACTION_CODEC),
  mk('runSleep', [], ACTION_CODEC),
]

export const LM_HOST_CONTRIBUTION = {
  package: LM_REMOTE_PACKAGE,
  face: 'host' as const,
  schemas: [] as readonly unknown[],
  model: { services: [] as readonly unknown[], events: [] as readonly unknown[], objects: [] as readonly unknown[] },
  invocations: LM_DESCRIPTORS,
}

export const LM_REMOTE_CONTRIBUTION: TypertRemoteContribution = {
  package: LM_REMOTE_PACKAGE,
  descriptors: LM_DESCRIPTORS,
}
