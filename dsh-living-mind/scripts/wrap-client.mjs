import { readFileSync, writeFileSync } from 'node:fs'

const raw = readFileSync(new URL('../lib-raw/client.cjs', import.meta.url), 'utf8')
const body = raw.replace(/\n?\/\/# sourceMappingURL=.*$/u, '').trimEnd()
const wrapped = `window.__ModuleLoader__.load({
\tid: "dsh-living-mind",
\tfactory: (require) => {
\t\tvar module = { exports: {} };
\t\tvar exports = module.exports;
${body}
\t\treturn module.exports;
\t}
});
`
writeFileSync(new URL('../lib/client.js', import.meta.url), wrapped)
console.log(`wrapped lib-raw/client.cjs -> lib/client.js (${wrapped.length} bytes)`)
