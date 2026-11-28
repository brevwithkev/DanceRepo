import { PoseLandmarker, type NormalizedLandmark } from '@mediapipe/tasks-vision'
import { visibilityColor, type VisibilityColor } from './frameStats'

const COLORS: Record<VisibilityColor, string> = {
  green: '#22c55e',
  yellow: '#eab308',
  red: '#ef4444',
}

/**
 * Draws the 33-point skeleton in the canvas's pixel space using unmirrored landmarks.
 * Mirror the canvas with the same CSS transform as the video so they line up.
 */
export function drawSkeleton(ctx: CanvasRenderingContext2D, landmarks: readonly NormalizedLandmark[] | null): void {
  const { width: w, height: h } = ctx.canvas
  ctx.clearRect(0, 0, w, h)
  if (!landmarks) return

  const scale = Math.max(w, h) / 1280
  ctx.lineWidth = 3 * scale
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.75)'
  ctx.beginPath()
  for (const { start, end } of PoseLandmarker.POSE_CONNECTIONS) {
    const a = landmarks[start]
    const b = landmarks[end]
    ctx.moveTo(a.x * w, a.y * h)
    ctx.lineTo(b.x * w, b.y * h)
  }
  ctx.stroke()

  const r = 6 * scale
  for (const p of landmarks) {
    ctx.fillStyle = COLORS[visibilityColor(p.visibility)]
    ctx.beginPath()
    ctx.arc(p.x * w, p.y * h, r, 0, Math.PI * 2)
    ctx.fill()
  }
}
