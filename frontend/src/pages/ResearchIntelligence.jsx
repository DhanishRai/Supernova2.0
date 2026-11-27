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
import { BrainCircuit, UploadCloud, Layers } from 'lucide-react'

export function ResearchIntelligence() {
  const { documents } = useWorkspace()
  const completedDocs = documents.filter((d) => d.status === 'completed')
  const hasCompleted = completedDocs.length > 0

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
        <div>
          <h2 className="text-2xl font-heading tracking-tight sm:text-3xl">
            Research Intelligence
          </h2>
          <p className="text-sm font-base text-muted-foreground mt-1">
            Cross-document synthesis, contradictions, emergent findings, and methodology matrices.
          </p>
        </div>
        <Badge variant="neutral" className="self-start sm:self-auto">
          Phase 3 Target
        </Badge>
      </div>

      {!hasCompleted ? (
        <Empty className="py-16 bg-white/70 border-2 border-dashed border-border">
          <EmptyHeader>
            <EmptyMedia variant="icon" className="bg-emerald-100">
              <BrainCircuit className="size-6 text-foreground" />
            </EmptyMedia>
            <EmptyTitle>No research intelligence available</EmptyTitle>
            <EmptyDescription>
              Upload and process papers on the Dashboard to generate multi-paper comparisons and synthesize key findings.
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
        <Card className="bg-emerald-50/80 hover:bg-emerald-100 border-2 border-border shadow-shadow">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Layers className="size-4" />
              Corpus Synthesis Staged
            </CardTitle>
            <CardDescription>
              {completedDocs.length} paper(s) indexed for intelligence analysis.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="rounded-base border-2 border-border bg-white p-6 text-center space-y-2 shadow-sm">
              <BrainCircuit className="size-10 mx-auto text-foreground/70" />
              <h3 className="font-heading text-base">Synthesis & Contradiction Matrix (Phase 3)</h3>
              <p className="text-xs max-w-md mx-auto text-muted-foreground">
                Automatic comparative tables, hypothesis validation, and literature gap analysis will be displayed here.
              </p>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}

export default ResearchIntelligence
