import { useEffect, useState } from 'react'
import { fetchHealth } from './api'
import CalibratePage from './pages/CalibratePage'
import CameraPage from './pages/CameraPage'
import PlayPage from './pages/PlayPage'

type Status = 'checking' | 'ok' | 'down'

function Home() {
  const [status, setStatus] = useState<Status>('checking')

  useEffect(() => {
    fetchHealth()
      .then((h) => setStatus(h.ok ? 'ok' : 'down'))
      .catch(() => setStatus('down'))
  }, [])

  return (
    <main>
      <h1>Just Dance Clone</h1>
      <p>
        Backend: <strong data-testid="backend-status">{status}</strong>
      </p>
      <ul>
        <li>
          <a href="/camera">Camera &amp; skeleton</a>
        </li>
        <li>
          <a href="/calibrate">Latency calibration</a>
        </li>
      </ul>
      <form
        onSubmit={(e) => {
          e.preventDefault()
          const id = String(new FormData(e.currentTarget).get('song') ?? '').trim()
          if (id) window.location.href = `/play/${encodeURIComponent(id)}`
        }}
      >
        <label>
          Play song <input name="song" placeholder="good-feeling" required pattern="[a-z0-9][a-z0-9\-]*" />
        </label>{' '}
        <button type="submit">Play</button>
      </form>
    </main>
  )
}

// Minimal path routing; Vite's dev server falls back to index.html for unknown paths.
function App() {
  const path = window.location.pathname.replace(/\/+$/, '')
  const play = /^\/play\/([a-z0-9][a-z0-9-]*)$/.exec(path)
  if (play) {
    // The full pose model by default; ?model=lite switches to the lite one.
    const model = new URLSearchParams(window.location.search).get('model') === 'lite' ? 'lite' : 'full'
    return <PlayPage songId={play[1]} model={model} />
  }
  switch (path) {
    case '/camera':
      return <CameraPage />
    case '/calibrate':
      return <CalibratePage />
    default:
      return <Home />
  }
}

export default App
