// The saved results of one play (POST /api/plays, "Download results"): everything needed to see
// why moves scored what they did, including the scoring config the play ran with.
import { SCORING_CONFIG } from '../scoring/config'
import type { TiltReport } from '../scoring/diagnostics'
import type { Landmark } from '../scoring/features'
import type { PlayResults } from '../scoring/liveScorer'
import type { SavedPlayerFrame } from '../scoring/rescore'

export const PLAY_SAVE_FORMAT = 'jd-play-results'
/** 2: playerFrames added, moves have judgedLagMs. */
export const PLAY_SAVE_VERSION = 2

export interface PlaySave {
  format: typeof PLAY_SAVE_FORMAT
  version: typeof PLAY_SAVE_VERSION
  song_id: string
  title: string
  /** ISO 8601 time the results were made. */
  createdAt: string
  /** Pose model, e.g. pose_landmarker_lite. */
  model: string
  mapSchemaVersion: number
  latencyMs: number
  results: PlayResults
  tilt: TiltReport
  /** Pose frames seen in the countdown's measuring window (any visibility). 0: nobody detected. */
  countdownFrames: number
  config: typeof SCORING_CONFIG
  /** Every player frame the scorer took (song time, world landmarks, visibility; 4 decimals), so
   * the play can be re-scored offline (frontend/scripts/rescore-play.mjs). Kept last. */
  playerFrames: SavedPlayerFrame[]
}

const r4 = (x: number) => Math.round(x * 1e4) / 1e4

/** A player frame as saved: the map's frame format ({t, world, vis}), rounded to 4 decimals. */
export function savedPlayerFrame(t: number, worldLandmarks: readonly Landmark[]): SavedPlayerFrame {
  return { t: r4(t), world: worldLandmarks.map((q) => [r4(q.x), r4(q.y), r4(q.z)]), vis: worldLandmarks.map((q) => r4(q.visibility ?? 1)) }
}

export function buildPlaySave(p: {
  songId: string
  title: string
  model: string
  mapSchemaVersion: number
  results: PlayResults
  tilt: TiltReport
  countdownFrames?: number
  playerFrames?: SavedPlayerFrame[]
  now?: Date
}): PlaySave {
  return {
    format: PLAY_SAVE_FORMAT,
    version: PLAY_SAVE_VERSION,
    song_id: p.songId,
    title: p.title,
    createdAt: (p.now ?? new Date()).toISOString(),
    model: p.model,
    mapSchemaVersion: p.mapSchemaVersion,
    latencyMs: p.results.latencyMs,
    results: p.results,
    tilt: p.tilt,
    countdownFrames: p.countdownFrames ?? 0,
    config: SCORING_CONFIG,
    playerFrames: p.playerFrames ?? [],
  }
}

/** File name for "Download results": <song>-<YYYYMMDD-HHMMSS>.json (UTC, like the backend's). */
export function playSaveFileName(save: Pick<PlaySave, 'song_id' | 'createdAt'>): string {
  const stamp = save.createdAt.replace(/\.\d+Z$/, '').replace(/[-:]/g, '').replace('T', '-')
  return `${save.song_id}-${stamp}.json`
}
