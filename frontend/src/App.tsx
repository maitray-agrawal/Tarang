import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { AppErrorBoundary } from './components/AppErrorBoundary'
import { Layout } from './components/Layout'
import { TarangProvider } from './context/TarangContext'
import { CommandCenter } from './pages/CommandCenter'
import { FailureLab } from './pages/FailureLab'
import { NotFound } from './pages/NotFound'
import { ResearchBench } from './pages/ResearchBench'
import { SignalsFusion } from './pages/SignalsFusion'

export function AppRoutes() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<CommandCenter />} />
        <Route path="/signals" element={<SignalsFusion />} />
        <Route path="/failures" element={<FailureLab />} />
        <Route path="/bench" element={<ResearchBench />} />
        <Route path="*" element={<NotFound />} />
      </Routes>
    </Layout>
  )
}

export function App() {
  return (
    <AppErrorBoundary>
      <TarangProvider>
        <BrowserRouter>
          <AppRoutes />
        </BrowserRouter>
      </TarangProvider>
    </AppErrorBoundary>
  )
}

export default App
