import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'
import Record from './pages/Record.tsx'

// Dev-only route: visiting /record (never linked from the app's own nav)
// loads the data-recording tool instead of the main app. No router
// library needed for a single unlinked path.
const isRecordRoute = window.location.pathname.replace(/\/$/, '') === '/record'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    {isRecordRoute ? <Record /> : <App />}
  </StrictMode>,
)