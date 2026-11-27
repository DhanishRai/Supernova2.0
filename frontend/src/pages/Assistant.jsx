import React from 'react'
import { Link } from 'react-router-dom'
import { useWorkspace } from '@/context/WorkspaceContext'
import {
  Empty,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
  EmptyDescription,
  EmptyContent,
} from '@/components/ui/empty'
import { Button } from '@/components/ui/button'
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { MessageSquareText, UploadCloud, Bot } from 'lucide-react'

export function Assistant() {
  const { documents } = useWorkspace()
  const completedDocs = documents.filter((d) => d.status === 'completed')
  const hasCompleted = completedDocs.length > 0

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
        <div>
          <h2 className="text-2xl font-heading tracking-tight sm:text-3xl">
            Knowledge Assistant
          </h2>
          <p className="text-sm font-base text-muted-foreground mt-1">
            Grounded Q&A chat assistant with exact citations into your internalized paper library.
          </p>
        </div>
        <Badge variant="neutral" className="self-start sm:self-auto">
          Phase 4 Target
        </Badge>
      </div>

      {!hasCompleted ? (
        <Empty className="py-16 bg-white/70 border-2 border-dashed border-border">
          <EmptyHeader>
            <EmptyMedia variant="icon" className="bg-sky-100">
              <MessageSquareText className="size-6 text-foreground" />
            </EmptyMedia>
            <EmptyTitle>No documents available for inquiry</EmptyTitle>
            <EmptyDescription>
              The assistant requires processed papers in your workspace to answer queries with precise grounding and citations.
            </EmptyDescription>
          </EmptyHeader>
          <EmptyContent>
            <Button nativeButton={false} render={<Link to="/" />} className="gap-2">
              <UploadCloud className="size-4" />
              Go to Dashboard to upload papers
            </Button>
          </EmptyContent>
        </Empty>
      ) : (
        <Card className="bg-sky-50/80 hover:bg-sky-100 border-2 border-border shadow-shadow">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Bot className="size-4" />
              Grounded Chat Interface
            </CardTitle>
            <CardDescription>
              {completedDocs.length} paper(s) loaded into assistant context.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="rounded-base border-2 border-border bg-white p-6 text-center space-y-2 shadow-sm">
              <MessageSquareText className="size-10 mx-auto text-foreground/70" />
              <h3 className="font-heading text-base">Conversational Q&A (Phase 4)</h3>
              <p className="text-xs max-w-md mx-auto text-muted-foreground">
                Ask targeted research questions and receive answers linked directly to page-level citations in your uploaded PDFs.
              </p>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}

export default Assistant
