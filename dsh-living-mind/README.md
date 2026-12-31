# dsh-living-mind

Native **DeepSeek Harness (DSH)** Cordis plugin for **Living Mind V3** — giving Qwen 4 Vanguard / Qwen 3.8 Max inside DeepSeek Harness full access to your neural cartridges (lobes), 100% lossless HippoRAG 2 Vault, automatic memorize/learn detection, unique tool icons, and the **Living Mind Hub** control center.

## Architecture (Zero GPU Conflict · Strict One-Model-at-a-Time)
- **Always-On CPU Bridge (`living_mind/dsh_bridge.py` on `127.0.0.1:8788`, `0.0 GB` GPU RAM):** Auto-spawned and supervised by `dsh-living-mind` whenever DeepSeek Harness starts. Serves all sealed cartridges, HippoRAG 2 Vault search, exact quote verification, auto-memorize detection, and durable SQLite WAL sleep queue with **zero GPU memory overhead** alongside Splash (`:8000`) or Strata (`:8080`).
- **One-Model GPU Sleep Worker (`tools/dsh_sleep_worker.py`):** When queued books/notes are ready to train into `12.76 MB` cartridges, coordinates cleanly via `/Users/ziongreen/modelctl stop` → trains isolated Qwen 4 MLX cartridge (`0.0%` forgetting) → flushes Metal cache → restarts `/Users/ziongreen/modelctl splash`.

## Surfaces Installed in DeepSeek Harness
1. **Left Sidebar + Living Mind Hub (`sidebar.panellist` + `main`, id `living-mind`):**
   - Live KPIs (sealed cartridges, MB on SSD, lossless Vault words/passages, `0.0 GB` GPU overhead, GPU lease status)
   - Auto-Memorize & Auto-Sleep-Study switches + **Run Sleep Study** button
   - Live Verified Mastery Scoreboard (66-Book KJV Bible + College Physics/Math/Chemistry/Biology)
   - Full Cartridge Manager (filter by branch, search, **Pin/Unpin**, **Enable/Disable**, **Rename**, **Re-Study**, **Delete**)
   - Instant Book/Fact Memorizer (paste notes or drop a local `.txt`/`.md`/`.pdf` path)
   - Live HippoRAG 2 Lossless Vault Search & Live Tool Activity Feed with unique custom SVG icons
2. **Inline Chat Turn-Tail (`conversation.chat.turnTail`) & 1-Click Memorize Action (`conversation.chat.assistant-actions`):**
   - Displays unique custom SVG icons for every Living Mind tool (`lm_route_lobes`, `lm_vault_search`, `lm_verify_quotes`, `lm_memorize`, `lm_manage_lobes`, `lm_run_sleep_study`) + woken cartridges + ms latency right inside chat.
3. **Inline Composer Pill (`conversation.input.left`) & Settings > General Row (`settings.general.item`).**
4. **Dynamic System Prompt (`ctx.systemPrompt.section` + `personaPrefix`) & Turn-End Auto-Detect (`agent/turn-stopping`).**
5. **Slash Commands:** `/living-mind [status|auto on|auto off|study|<text|/path/to/book>]` and `/memorize <text|/path/to/book>`.

## Develop & Verify
```sh
npm run typecheck   # tsc --noEmit
npm run build       # tsdown + wrap-client + check-client-bundle
npm test            # tsx --test tests/*.test.ts
```
