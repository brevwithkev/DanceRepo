// A synthetic play save used by the play-save and rescore tests.
import { asymmetric, dance, otherSide, record } from '../../scoring/__fixtures__/synthetic'
import { coachPosture, mapFrameLandmarks, postureStat, segmentTilts, tiltReport } from '../../scoring/diagnostics'
import { playerFeatureFrames } from '../../scoring/features'
import { LiveScorer } from '../../scoring/liveScorer'
import { buildPlaySave, savedPlayerFrame } from '../playSave'

/**
 * A play with every kind of move: danced, paused, wrong side, excluded, unscorable (the player
 * leaves at 7.2 s). backend/tests/fixtures/play_save_sample.json was written from exactly this.
 * The player is recorded at 10 fps to keep that fixture small.
 */
export function samplePlay() {
  const coachRec = record(dance, { durationS: 9, seed: 1 })
  const coach = playerFeatureFrames(coachRec.frames)
  const player = record((t) => (t < 4 ? dance(t - 0.15) : otherSide(asymmetric)(t)), { durationS: 7.2, fps: 10, seed: 4 })
  const moves = [1, 2, 3, 4, 5, 6, 7].map((s, id) => ({ id, start: s, end: s + 1, excluded: id === 5 }))
  const scorer = new LiveScorer(coach, moves, 150)
  const tilts = []
  const playerFrames = []
  for (const f of player.frames) {
    if (f.t >= 3.1 && f.t < 3.2) scorer.markPause(3.15)
    if (scorer.addPlayerFrame(f.t, playerFeatureFrames([f])[0].features)) playerFrames.push(savedPlayerFrame(f.t, f.worldLandmarks))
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
    playerFrames,
    now: new Date('2026-11-28T20:31:05.000Z'),
  })
}

/** The coach recording samplePlay() uses, in map frame format. */
export function sampleMapFrames() {
  return record(dance, { durationS: 9, seed: 1 }).frames.map((f) => ({
    t: f.t,
    world: f.worldLandmarks.map((q) => [q.x, q.y, q.z]),
    vis: f.worldLandmarks.map((q) => q.visibility),
  }))
}
