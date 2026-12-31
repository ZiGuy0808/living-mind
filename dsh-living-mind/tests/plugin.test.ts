import assert from 'node:assert/strict'
import test from 'node:test'
import { readLivingMindConfig } from '../src/config.ts'
import { buildLivingMindPromptSection } from '../src/index.ts'
import { LM_DESCRIPTORS, parseHubWire } from '../src/wire.ts'

test('readLivingMindConfig defaults are safe and local', () => {
  const cfg = readLivingMindConfig(undefined)
  assert.equal(cfg.enabled, true)
  assert.equal(cfg.autoMemorize, true)
  assert.equal(cfg.autoSleepStudy, true)
  assert.equal(cfg.bridgePort, 8788)
  assert.equal(cfg.dataDir, 'data_qwen4')
})

test('parseHubWire parses valid hub payload cleanly', () => {
  const wire = parseHubWire({
    connected: true,
    enabled: true,
    autoMemorize: true,
    autoSleepStudy: false,
    workerRunning: false,
    gpuLeaseHolder: null,
    totalLobes: 27,
    sealedLobes: 27,
    pinnedLobes: 2,
    totalLobeMb: 248.97,
    totalVaultWords: 876616,
    totalVaultPassages: 25376,
    pendingSleepJobs: 1,
    gpuOverheadGb: 0,
    lobes: [
      {
        lobe_id: 'kjv_05_gospels',
        name: 'KJV Gospels',
        domain: 'knowledge_engineering',
        sealed: true,
        status: 'sealed',
        size_mb: 12.76,
        rank: 16,
        method: 'kjv_66book_sharded_focal_study',
        pinned: true,
        enabled: true,
        word_count: 112945,
        passage_count: 3655,
        mastery_pre: 0.7,
        mastery_post: 0.9,
      },
    ],
    sleepJobs: [],
    recentTools: [
      {
        id: 1,
        ts: 1700000000,
        tool: 'lm_route_lobes',
        iconKind: 'route',
        summary: 'Woke kjv_05_gospels',
        detail: 'Acts 20:9',
        ok: true,
        ms: 7.4,
        lobes: ['kjv_05_gospels'],
      },
    ],
    benchmarksJson: '{}',
    note: null,
  })
  assert.equal(wire.sealedLobes, 27)
  assert.equal(wire.lobes[0]?.lobe_id, 'kjv_05_gospels')
  assert.equal(wire.recentTools[0]?.iconKind, 'route')
})

test('buildLivingMindPromptSection includes every core tool and pinned cartridge', () => {
  const wire = parseHubWire({
    connected: true,
    sealedLobes: 5,
    totalVaultWords: 100000,
    lobes: [{ lobe_id: 'academic_physics', name: 'College Physics', domain: 'academic_college', sealed: true, pinned: true, enabled: true }],
  })
  const prompt = buildLivingMindPromptSection(wire)
  for (const tool of ['lm_route_lobes', 'lm_vault_search', 'lm_verify_quotes', 'lm_memorize', 'lm_manage_lobes', 'lm_run_sleep_study']) {
    assert.ok(prompt.includes(tool), `prompt missing ${tool}`)
  }
  assert.ok(prompt.includes('College Physics (academic_physics)'))
})

test('LM_DESCRIPTORS exposes all 8 expected Typert remotes', () => {
  const methods = LM_DESCRIPTORS.map((d) => d.method)
  assert.deepEqual(methods, ['hub', 'setSettings', 'updateLobe', 'deleteLobe', 'studyLobe', 'memorize', 'searchVault', 'runSleep'])
})
