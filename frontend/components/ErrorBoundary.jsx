import React from 'react'
import { Alert, AlertTitle, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { AlertOctagon, RotateCcw } from 'lucide-react'

export class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props)
    this.state = { hasError: false, error: null }
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error }
  }

  componentDidCatch(error, errorInfo) {
    console.error('ErrorBoundary caught error:', error, errorInfo)
  }

  handleReset = () => {
    this.setState({ hasError: false, error: null })
    window.location.reload()
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="flex min-h-[50vh] flex-col items-center justify-center p-6 text-center">
          <div className="w-full max-w-lg space-y-4">
            <Alert variant="destructive">
              <AlertOctagon className="size-5" />
              <AlertTitle>Application Error</AlertTitle>
              <AlertDescription>
                {this.state.error?.message || 'An unexpected rendering error occurred in the workspace.'}
                <div className="mt-2 text-xs text-white/80">
                  Please reload the application or verify your input files.
                </div>
              </AlertDescription>
            </Alert>
            <div className="flex justify-center">
              <Button type="button" onClick={this.handleReset} className="gap-2">
                <RotateCcw className="size-4" />
                Reload workspace
              </Button>
            </div>
          </div>
        </div>
      )
    }

    return this.props.children
  }
}

export default ErrorBoundary

