import { defineConfig } from 'tsdown'

export default defineConfig([
  {
    entry: ['src/index.ts'],
    outDir: 'lib',
    format: ['esm'],
    dts: true,
    platform: 'node',
    fixedExtension: false,
    external: [/^@deepseek-ai\//, /^node:/],
  },
  {
    entry: ['src/client.tsx'],
    outDir: 'lib-raw',
    format: ['cjs'],
    dts: false,
    platform: 'browser',
    inputOptions: { platform: 'browser' },
    external: [/^@deepseek-ai\//, /^react(\/|$)/],
  },
])
