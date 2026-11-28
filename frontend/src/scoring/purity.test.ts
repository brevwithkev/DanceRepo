// Guard for the CLAUDE.md rule: src/scoring is pure TypeScript with no DOM, camera,
// React or MediaPipe code, so it can run unchanged in Node (scripts/rescore.ts).
import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'

const SCORING_DIR = fileURLToPath(new URL('.', import.meta.url))
const FORBIDDEN = [
  /\bdocument\./,
  /\bwindow\./,
  /\bnavigator\./,
  /\bHTML\w*Element\b/,
  /\bgetUserMedia\b/,
  /\brequestAnimationFrame\b/,
  /from\s+['"]react/,
  /from\s+['"]@mediapipe\//,
]

function sourceFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const p = join(dir, name)
    if (statSync(p).isDirectory()) return name === '__fixtures__' ? [] : sourceFiles(p)
    return /\.tsx?$/.test(name) && !/\.test\.ts$/.test(name) ? [p] : []
  })
}

describe('src/scoring purity', () => {
  it('has no DOM, camera, React or MediaPipe code', () => {
    const offenders: string[] = []
    for (const file of sourceFiles(SCORING_DIR)) {
      const text = readFileSync(file, 'utf8')
      for (const re of FORBIDDEN) if (re.test(text)) offenders.push(`${file}: ${re}`)
    }
    expect(offenders).toEqual([])
  })
})
