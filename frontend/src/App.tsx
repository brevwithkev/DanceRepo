import { useEffect, useState } from 'react'
import { fetchHealth } from './api'

type Status = 'checking' | 'ok' | 'down'

function App() {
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
    </main>
  )
}

export default App
