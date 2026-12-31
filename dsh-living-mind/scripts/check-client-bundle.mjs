import { readFileSync } from 'node:fs'

const code = readFileSync(new URL('../lib/client.js', import.meta.url), 'utf8')
if (!code.startsWith('window.__ModuleLoader__.load({')) {
  throw new Error('lib/client.js missing __ModuleLoader__ envelope')
}
if (!code.includes('id: "dsh-living-mind"')) {
  throw new Error('lib/client.js missing plugin id "dsh-living-mind"')
}
if (code.includes('node:child_process') || code.includes('node:fs')) {
  throw new Error('lib/client.js leaked Node builtin import into browser bundle')
}
console.log(`check-client-bundle OK (${code.length} bytes)`)
