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
import { Network, UploadCloud, Sparkles } from 'lucide-react'

export function KnowledgeMap() {
  const { documents } = useWorkspace()
  const completedDocs = documents.filter((d) => d.status === 'completed')
  const hasCompleted = completedDocs.length > 0

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
        <div>
          <h2 className="text-2xl font-heading tracking-tight sm:text-3xl">
            Knowledge Map
          </h2>
          <p className="text-sm font-base text-muted-foreground mt-1">
            Visual interactive graph of concepts, entities, and citations across uploaded papers.
          </p>
        </div>
        <Badge variant="neutral" className="self-start sm:self-auto">
          Phase 2 Target
        </Badge>
      </div>

      {!hasCompleted ? (
        <Empty className="py-16 bg-white/70 border-2 border-dashed border-border">
          <EmptyHeader>
            <EmptyMedia variant="icon" className="bg-violet-100">
              <Network className="size-6 text-foreground" />
            </EmptyMedia>
            <EmptyTitle>No papers internalized yet</EmptyTitle>
            <EmptyDescription>
              The knowledge map requires at least one fully parsed research paper to construct entity relationships and graph hierarchies.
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
        <Card className="bg-violet-50/80 hover:bg-violet-100 border-2 border-border shadow-shadow">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Sparkles className="size-4" />
              Graph Construction Ready
            </CardTitle>
            <CardDescription>
              {completedDocs.length} paper(s) are ready for interactive visualization.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="rounded-base border-2 border-border bg-white p-6 text-center space-y-2 shadow-sm">
              <Network className="size-10 mx-auto text-foreground/70" />
              <h3 className="font-heading text-base">Interactive React Flow Canvas (Phase 2)</h3>
              <p className="text-xs max-w-md mx-auto text-muted-foreground">
                The graph canvas will render cluster nodes, cross-paper citation links, and concept hierarchies here.
              </p>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}

export default KnowledgeMap
