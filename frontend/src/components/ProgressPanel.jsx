import React from 'react'
import { useWorkspace } from '@/context/WorkspaceContext'
import { Badge } from '@/components/ui/badge'
import { Progress } from '@/components/ui/progress'
import { Button } from '@/components/ui/button'
import { Alert, AlertTitle, AlertDescription } from '@/components/ui/alert'
import {
  CheckCircle2,
  Clock,
  Loader2,
  AlertTriangle,
  RotateCcw,
  FileText,
  Trash2,
} from 'lucide-react'

function StatusBadge({ status }) {
  switch (status) {
    case 'completed':
      return (
        <Badge className="bg-emerald-100 text-emerald-950 border-2 border-border font-medium">
          <CheckCircle2 className="size-3 mr-1 text-emerald-700" />
          Completed
        </Badge>
      )
    case 'processing':
    case 'uploaded':
      return (
        <Badge className="bg-sky-100 text-sky-950 border-2 border-border font-medium">
          <Loader2 className="size-3 mr-1 animate-spin text-sky-700" />
          Processing
        </Badge>
      )
    case 'queued':
      return (
        <Badge className="bg-amber-100 text-amber-950 border-2 border-border font-medium">
          <Clock className="size-3 mr-1 text-amber-700" />
          Queued
        </Badge>
      )
    case 'uploading':
      return (
        <Badge className="bg-sky-100 text-sky-950 border-2 border-border font-medium">
          <Loader2 className="size-3 mr-1 animate-spin text-sky-700" />
          Uploading
        </Badge>
      )
    case 'failed':
      return (
        <Badge className="bg-rose-100 text-rose-950 border-2 border-border font-medium">
          <AlertTriangle className="size-3 mr-1 text-rose-700" />
          Failed
        </Badge>
      )
    default:
      return <Badge variant="neutral">{status}</Badge>
  }
}

export function ProgressPanel() {
  const { documents, retryDocument, removeDocument } = useWorkspace()

  if (documents.length === 0) {
    return (
      <div className="rounded-base border-2 border-dashed border-border bg-secondary-background p-6 text-center text-sm font-base text-muted-foreground">
        No documents currently in queue. Upload research papers to begin processing.
      </div>
    )
  }

  return (
    <div className="space-y-3">
      {documents.map((doc) => {
        const isFailed = doc.status === 'failed'
        const isCompleted = doc.status === 'completed'

        return (
          <div
            key={doc.localId}
            className="rounded-base border-2 border-border bg-background p-4 shadow-shadow space-y-3 transition-all hover:translate-x-boxShadowX hover:translate-y-boxShadowY hover:shadow-none motion-reduce:hover:transform-none motion-reduce:transition-none"
          >
            {/* Header info */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <div className="flex items-center gap-2.5 min-w-0">
                <div className="flex size-8 shrink-0 items-center justify-center rounded-base border-2 border-border bg-secondary-background">
                  <FileText className="size-4" />
                </div>
                <div className="min-w-0 flex-1">
                  <p className="font-heading text-sm truncate">{doc.filename}</p>
                  <p className="text-xs font-base text-muted-foreground">
                    Stage: <span className="font-heading text-foreground">{doc.stage || 'Waiting...'}</span>
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-2 self-start sm:self-auto shrink-0">
                <StatusBadge status={doc.status} />
                <Button
                  type="button"
                  variant="neutral"
                  size="icon"
                  className="size-7 cursor-pointer"
                  onClick={() => removeDocument(doc.localId)}
                  aria-label={`Remove ${doc.filename}`}
                >
                  <Trash2 className="size-3.5" />
                </Button>
              </div>
            </div>

            {/* Progress Bar */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs font-base text-muted-foreground">
                <span>Internalization progress</span>
                <span className="font-heading text-foreground">{doc.progress}%</span>
              </div>
              <Progress value={doc.progress} />
            </div>

            {/* Error banner & Retry button on failure */}
            {isFailed && (
              <div className="space-y-2 pt-1">
                <Alert variant="destructive">
                  <AlertTriangle className="size-4" />
                  <AlertTitle>Internalization Error</AlertTitle>
                  <AlertDescription>
                    {doc.error || 'An unexpected failure occurred while analyzing the paper.'}
                    <div className="mt-1 text-xs">
                      Check that the document is not password-protected and retry processing.
                    </div>
                  </AlertDescription>
                </Alert>

                <div className="flex justify-end">
                  <Button
                    type="button"
                    variant="neutral"
                    size="sm"
                    onClick={() => retryDocument(doc.localId)}
                    className="cursor-pointer gap-1.5"
                  >
                    <RotateCcw className="size-3.5" />
                    Retry processing
                  </Button>
                </div>
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}

export default ProgressPanel

