import { homedir } from 'node:os'
import { join } from 'node:path'
import Schema from '@deepseek-ai/schemastery'

export interface LivingMindConfigValues {
  readonly enabled: boolean
  readonly autoMemorize: boolean
  readonly autoSleepStudy: boolean
  readonly bridgePort: number
  readonly livingMindDir: string
  readonly dataDir: string
}

export const DEFAULT_LIVING_MIND_DIR = process.env.LIVING_MIND_DIR || join(homedir(), 'living-mind')
export const DEFAULT_DATA_DIR = 'data_qwen4'
export const DEFAULT_BRIDGE_PORT = 8788

export const Config: Schema<LivingMindConfigValues> = Schema.object({
  enabled: Schema.boolean().default(true).description('Enable Living Mind V3 cartridges, HippoRAG 2 Vault, and Hub in DeepSeek Harness.'),
  autoMemorize: Schema.boolean().default(true).description('Automatically detect memorize/learn requests and durable teachings in chat.'),
  autoSleepStudy: Schema.boolean().default(true).description('Automatically run One-Model-at-a-Time GPU Sleep Study when new books/notes are queued.'),
  bridgePort: Schema.number().default(DEFAULT_BRIDGE_PORT).description('Local loopback port for the CPU-only Living Mind Bridge (0 GB GPU RAM).'),
  livingMindDir: Schema.string().default(DEFAULT_LIVING_MIND_DIR).description('Path to the local Living Mind repository.'),
  dataDir: Schema.string().default(DEFAULT_DATA_DIR).description('Living Mind data directory containing vault.db and lobes/.'),
})

export function readLivingMindConfig(raw: unknown): LivingMindConfigValues {
  const rec = (raw && typeof raw === 'object' && !Array.isArray(raw)) ? (raw as Record<string, unknown>) : {}
  const portRaw = typeof rec.bridgePort === 'number' && Number.isInteger(rec.bridgePort) && rec.bridgePort > 1024 && rec.bridgePort < 65535
    ? rec.bridgePort
    : DEFAULT_BRIDGE_PORT
  return {
    enabled: rec.enabled !== false,
    autoMemorize: rec.autoMemorize !== false,
    autoSleepStudy: rec.autoSleepStudy !== false,
    bridgePort: portRaw,
    livingMindDir: typeof rec.livingMindDir === 'string' && rec.livingMindDir.trim() !== ''
      ? rec.livingMindDir.trim()
      : DEFAULT_LIVING_MIND_DIR,
    dataDir: typeof rec.dataDir === 'string' && rec.dataDir.trim() !== ''
      ? rec.dataDir.trim()
      : DEFAULT_DATA_DIR,
  }
}
