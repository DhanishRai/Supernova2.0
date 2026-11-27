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
import { GraduationCap, UploadCloud, BookCheck } from 'lucide-react'

export function LearningWorkspace() {
  const { documents } = useWorkspace()
  const completedDocs = documents.filter((d) => d.status === 'completed')
  const hasCompleted = completedDocs.length > 0

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
        <div>
          <h2 className="text-2xl font-heading tracking-tight sm:text-3xl">
            Learning & Quiz Workspace
          </h2>
          <p className="text-sm font-base text-muted-foreground mt-1">
            Curated progressive learning pathways and interactive recall quizzes based on internalized research.
          </p>
        </div>
        <Badge variant="neutral" className="self-start sm:self-auto">
          Phase 5 Target
        </Badge>
      </div>

      {!hasCompleted ? (
        <Empty className="py-16 bg-white/70 border-2 border-dashed border-border">
          <EmptyHeader>
            <EmptyMedia variant="icon" className="bg-amber-100">
              <GraduationCap className="size-6 text-foreground" />
            </EmptyMedia>
            <EmptyTitle>No curriculum generated yet</EmptyTitle>
            <EmptyDescription>
              To generate personalized learning objectives and quizzes, upload your research papers on the Dashboard first.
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
        <Card className="bg-amber-50/80 hover:bg-amber-100 border-2 border-border shadow-shadow">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <BookCheck className="size-4" />
              Learning Pathway Ready
            </CardTitle>
            <CardDescription>
              Curriculum derived from {completedDocs.length} internalized paper(s).
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="rounded-base border-2 border-border bg-white p-6 text-center space-y-2 shadow-sm">
              <GraduationCap className="size-10 mx-auto text-foreground/70" />
              <h3 className="font-heading text-base">Interactive Learning Curriculum (Phase 5)</h3>
              <p className="text-xs max-w-md mx-auto text-muted-foreground">
                Step-by-step reading modules, concept mastery checks, and active recall quizzes will be presented here.
              </p>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}

export default LearningWorkspace
