import { Component, type ErrorInfo, type ReactNode } from 'react'

interface Props {
  children: ReactNode
}

interface State {
  hasError: boolean
  message: string
}

export class AppErrorBoundary extends Component<Props, State> {
  state: State = {
    hasError: false,
    message: '',
  }

  static getDerivedStateFromError(error: Error): State {
    return {
      hasError: true,
      message: error.message || 'Unexpected UI rendering error.',
    }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    if (import.meta.env.DEV) {
      console.error('TARANG UI ErrorBoundary caught:', error, info)
    }
  }

  render() {
    if (this.state.hasError) {
      return (
        <div
          role="alert"
          className="min-h-screen bg-[#F6F7F8] text-[#0F1B22] flex items-center justify-center p-6"
        >
          <div className="max-w-md w-full tarang-card p-6 space-y-3 border-[#D64545]/45 bg-white">
            <h1 className="text-base font-bold text-[#991B1B]">
              TARANG Interface Recovery
            </h1>
            <p className="text-xs text-[#475569]">
              An unexpected telemetry payload caused a rendering fault. Safe recovery keeps all session data isolated.
            </p>
            <p className="text-[11px] font-mono text-[#991B1B] break-words">
              {this.state.message}
            </p>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="px-3 py-1.5 rounded-lg bg-[#0E7C7B] hover:bg-[#0A5C5B] text-white text-xs font-semibold"
            >
              Reload Console
            </button>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}
