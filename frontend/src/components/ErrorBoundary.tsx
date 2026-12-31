import { Component, type ErrorInfo, type ReactNode } from 'react'
import { AlertCircle } from 'lucide-react'

interface Props {
  children: ReactNode
  resetKey?: string
}

interface State {
  hasError: boolean
  message: string
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false, message: '' }

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error.message || 'Unexpected rendering error.' }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Meridian UI ErrorBoundary caught:', error, info)
  }

  componentDidUpdate(prevProps: Props): void {
    if (prevProps.resetKey !== this.props.resetKey && this.state.hasError) {
      this.setState({ hasError: false, message: '' })
    }
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="callout critical" style={{ margin: '12px 0' }}>
          <AlertCircle size={18} />
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <strong>This view encountered a rendering error</strong>
            <span className="mono" style={{ fontSize: 12 }}>{this.state.message}</span>
            <div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => this.setState({ hasError: false, message: '' })}
              >
                Retry view
              </button>
            </div>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}
