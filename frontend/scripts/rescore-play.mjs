// Re-score a saved play (data/plays/<song>-<timestamp>.json) with the CURRENT scoring code and
// config, and print old vs new total, rating counts and per-factor losses. The scoring is the
// TypeScript in src/scoring (the one implementation), loaded through Vite's module runner, so no
// build step and no extra dependency.
//
//   cd frontend
//   npm run rescore -- ..\data\plays\the-greatest-20261130-013956.json
//   npm run rescore -- <play.json> --map <map.json>     (default: data/maps/<song_id>.json)
//   npm run rescore -- <play.json> --out <file.json>    (also write the re-scored save; play_table.py reads it)
import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { runnerImport } from 'vite'

const frontend = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const repo = resolve(frontend, '..')

function usage(msg) {
  if (msg) console.error(msg)
  console.error('usage: npm run rescore -- <play.json> [--map <map.json>] [--out <file.json>]')
  process.exit(2)
}

const args = process.argv.slice(2)
let file = null
let mapPath = null
let out = null
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--map') mapPath = args[++i]
  else if (args[i] === '--out') out = args[++i]
  else if (args[i].startsWith('--')) usage(`unknown option ${args[i]}`)
  else if (file === null) file = args[i]
  else usage('only one play file')
}
if (!file) usage()

const save = JSON.parse(readFileSync(file, 'utf8'))
if (!Array.isArray(save.playerFrames) || save.playerFrames.length === 0)
  usage(`${file} has no playerFrames (saved before version 2), so it can't be re-scored`)
mapPath ??= resolve(repo, 'data', 'maps', `${save.song_id}.json`)
const map = JSON.parse(readFileSync(mapPath, 'utf8'))

const load = (p) => runnerImport(resolve(frontend, p), { root: frontend, configFile: false, logLevel: 'silent' }).then((r) => r.module)
const { SCORING_CONFIG } = await load('src/scoring/config.ts')
const { coachFeatureFrames } = await load('src/scoring/features.ts')
const { rescorePlay, savedFeatureFrames, compareResults, formatComparison } = await load('src/scoring/rescore.ts')

const fresh = rescorePlay(save.results, savedFeatureFrames(save.playerFrames), coachFeatureFrames(map.frames))
console.log(`${save.title ?? save.song_id} (${save.song_id})  played ${save.createdAt}  model ${save.model}  latency ${save.latencyMs} ms`)
console.log(`${save.playerFrames.length} player frames, map ${mapPath}`)
console.log(`old: the config saved with the play; new: the current src/scoring/config.ts\n`)
console.log(formatComparison(compareResults(save.results, fresh)))

const changed = Object.keys(SCORING_CONFIG).filter((k) => JSON.stringify(SCORING_CONFIG[k]) !== JSON.stringify(save.config?.[k]))
if (changed.length) console.log(`\nconfig changed since the play: ${changed.map((k) => `${k} ${JSON.stringify(save.config?.[k])} -> ${JSON.stringify(SCORING_CONFIG[k])}`).join(', ')}`)

if (out) {
  const { playerFrames, ...rest } = save
  const head = JSON.stringify({ ...rest, results: fresh, config: SCORING_CONFIG, rescoredAt: new Date().toISOString(), rescoredFrom: file }, null, 1)
  // Like backend/app/plays.py: indented, one line per player frame.
  const frames = playerFrames.map((f) => '  ' + JSON.stringify(f)).join(',\n')
  writeFileSync(out, `${head.slice(0, -2)},\n "playerFrames": [\n${frames}\n ]\n}`)
  console.log(`\nwrote ${out}`)
}
