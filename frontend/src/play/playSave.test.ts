import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { SCORING_CONFIG } from '../scoring/config'
import { samplePlay } from './__fixtures__/samplePlay'
import { PLAY_SAVE_FORMAT, playSaveFileName, savedPlayerFrame } from './playSave'

const save = samplePlay()

describe('play save', () => {
  it('has the song, model, latency, results, diagnostics, tilt and the scoring config', () => {
    expect(save).toMatchObject({ format: PLAY_SAVE_FORMAT, version: 2, song_id: 'sample-song', latencyMs: 150, createdAt: '2026-11-28T20:31:05.000Z' })
    expect(save.config).toEqual(SCORING_CONFIG)
    expect(save.results.moves.map((m) => m.status)).toEqual(['scored', 'paused', 'paused', 'scored', 'scored', 'excluded', 'scored'])
    expect(save.results.moves[0].segmentErrorDeg).not.toBeNull()
    expect(save.results.moves[6].unscorable).toBe(true)
    expect(save.tilt.verdictFrom).toBe('countdown')
    expect(save.playerFrames).toHaveLength(72)
    expect(Object.keys(save).at(-1)).toBe('playerFrames')
  })

  it('saves player frames in the map frame format, rounded to 4 decimals, never mirrored', () => {
    const f = savedPlayerFrame(1.234567, [{ x: 0.123456, y: -0.5, z: 0.0000449, visibility: 0.987654 }, { x: -1, y: 2, z: 3 }])
    expect(f).toEqual({ t: 1.2346, world: [[0.1235, -0.5, 0], [-1, 2, 3]], vis: [0.9877, 1] })
    const p = save.playerFrames[0]
    expect(p.world).toHaveLength(33)
    expect(p.vis).toHaveLength(33)
  })

  it('survives a JSON round trip (what gets posted and downloaded)', () => {
    const back = JSON.parse(JSON.stringify(save))
    expect(back.results.moves[0].score).toBe(save.results.moves[0].score)
    expect(back.results.breakdown.moves).toBe(3)
  })

  it('names downloads <song>-<YYYYMMDD-HHMMSS>.json', () => {
    expect(playSaveFileName(save)).toBe('sample-song-20261128-203105.json')
  })
})

describe('backend/tests/fixtures/play_save_sample.json (read by backend/scripts/play_table.py)', () => {
  const sample = JSON.parse(readFileSync(new URL('../../../backend/tests/fixtures/play_save_sample.json', import.meta.url), 'utf8'))
  /** Every key path of a JSON value; array elements share one path ([]). */
  const shape = (v: unknown, path = ''): string[] =>
    v && typeof v === 'object'
      ? Array.isArray(v)
        ? [...new Set(v.flatMap((x) => shape(x, `${path}[]`)))]
        : Object.entries(v).flatMap(([k, x]) => [`${path}.${k}`, ...shape(x, `${path}.${k}`)])
      : []

  it('is what the current play code saves (regenerate it with samplePlay() if the format changes)', () => {
    const fresh = JSON.parse(JSON.stringify(save))
    const want = new Set(shape(fresh))
    const got = new Set(shape(sample))
    expect([...want].filter((p) => !got.has(p))).toEqual([])
    expect([...got].filter((p) => !want.has(p))).toEqual([])
    // Same code, same inputs: the same numbers (config included).
    expect(sample.results).toEqual(fresh.results)
    expect(sample.config).toEqual(fresh.config)
  })
})
