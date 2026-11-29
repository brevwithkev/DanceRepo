import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { asymmetric, dance, otherSide, record } from '../scoring/__fixtures__/synthetic'
import { SCORING_CONFIG } from '../scoring/config'
import { coachPosture, mapFrameLandmarks, postureStat, segmentTilts, tiltReport } from '../scoring/diagnostics'
import { playerFeatureFrames } from '../scoring/features'
import { LiveScorer } from '../scoring/liveScorer'
import { PLAY_SAVE_FORMAT, buildPlaySave, playSaveFileName } from './playSave'

/**
 * A play with every kind of move: danced, paused, wrong side, excluded, unscorable (the player
 * leaves at 7.2 s). backend/tests/fixtures/play_save_sample.json was written from exactly this.
 */
function samplePlay() {
  const coachRec = record(dance, { durationS: 9, seed: 1 })
  const coach = playerFeatureFrames(coachRec.frames)
  const player = record((t) => (t < 4 ? dance(t - 0.15) : otherSide(asymmetric)(t)), { durationS: 7.2, seed: 4 })
  const moves = [1, 2, 3, 4, 5, 6, 7].map((s, id) => ({ id, start: s, end: s + 1, excluded: id === 5 }))
  const scorer = new LiveScorer(coach, moves, 150)
  const tilts = []
  for (const f of player.frames) {
    if (f.t >= 3.1 && f.t < 3.2) scorer.markPause(3.15)
    scorer.addPlayerFrame(f.t, playerFeatureFrames([f])[0].features)
    tilts.push(segmentTilts(f.worldLandmarks))
    scorer.tick(f.t)
  }
  scorer.flush(9)
  const mapFrames = coachRec.frames.map((f) => ({ world: f.worldLandmarks.map((q) => [q.x, q.y, q.z]), vis: f.worldLandmarks.map((q) => q.visibility) }))
  return buildPlaySave({
    songId: 'sample-song',
    title: 'Sample Song',
    model: 'pose_landmarker_lite',
    mapSchemaVersion: 1,
    results: scorer.results(),
    tilt: tiltReport(postureStat(tilts.slice(0, 20)), postureStat(tilts), coachPosture(mapFrameLandmarks(mapFrames))),
    countdownFrames: 20,
    now: new Date('2026-11-28T20:31:05.000Z'),
  })
}

const save = samplePlay()

describe('play save', () => {
  it('has the song, model, latency, results, diagnostics, tilt and the scoring config', () => {
    expect(save).toMatchObject({ format: PLAY_SAVE_FORMAT, version: 1, song_id: 'sample-song', latencyMs: 150, createdAt: '2026-11-28T20:31:05.000Z' })
    expect(save.config).toEqual(SCORING_CONFIG)
    expect(save.results.moves.map((m) => m.status)).toEqual(['scored', 'paused', 'paused', 'scored', 'scored', 'excluded', 'scored'])
    expect(save.results.moves[0].segmentErrorDeg).not.toBeNull()
    expect(save.results.moves[6].unscorable).toBe(true)
    expect(save.tilt.verdictFrom).toBe('countdown')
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
