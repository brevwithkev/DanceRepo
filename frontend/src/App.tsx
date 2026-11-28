import { useEffect, useState } from 'react'
import { fetchHealth } from './api'
import CalibratePage from './pages/CalibratePage'
import CameraPage from './pages/CameraPage'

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
    </main>
  )
}

// Minimal path routing; Vite's dev server falls back to index.html for unknown paths.
function App() {
  switch (window.location.pathname.replace(/\/+$/, '')) {
    case '/camera':
      return <CameraPage />
    case '/calibrate':
      return <CalibratePage />
    default:
      return <Home />
  }
}

export default App
