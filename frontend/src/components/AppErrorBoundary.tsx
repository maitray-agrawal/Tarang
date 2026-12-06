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
          data-testid="app-error-boundary"
          className="min-h-screen bg-[#F6F7F8] text-[#0F1B22] flex items-center justify-center p-6"
        >
          <div className="max-w-lg w-full tarang-card p-6 md:p-8 space-y-4 border-[#D64545]/45 bg-white">
            <div className="flex items-center gap-3">
              <div className="w-9 h-9 rounded-lg bg-[#0E7C7B] flex items-center justify-center text-white font-mono font-bold text-sm shrink-0">
                T
              </div>
              <div>
                <div className="text-[10px] font-mono uppercase tracking-[0.16em] text-[#991B1B] font-bold">
                  TARANG · Safe Fault Recovery
                </div>
                <h1 className="text-lg font-bold text-[#0F1B22]">
                  Interface Recovery Mode
                </h1>
              </div>
            </div>
            <p className="text-xs text-[#475569]">
              An unexpected telemetry payload triggered the route error boundary. Backend session state remains isolated.
            </p>
            <p className="text-[11px] font-mono text-[#991B1B] bg-[#FEF2F2] border border-[#D64545]/30 rounded-lg p-2.5 break-words">
              {this.state.message}
            </p>
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <button
                type="button"
                onClick={() => window.location.assign('/')}
                className="px-3.5 py-2 rounded-lg bg-[#0E7C7B] hover:bg-[#0A5C5B] text-white text-xs font-semibold"
              >
                Back to Command Center
              </button>
              <button
                type="button"
                onClick={() => window.location.reload()}
                className="px-3.5 py-2 rounded-lg border border-[#E6E9EC] bg-[#F8FAFC] hover:bg-[#F1F5F9] text-[#0F1B22] text-xs font-semibold"
              >
                Reload Console
              </button>
            </div>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}
