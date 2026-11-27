import React from 'react'
import { Link } from 'react-router-dom'
import { useWorkspace } from '@/context/WorkspaceContext'
import { UploadPanel } from '@/components/UploadPanel'
import { ProgressPanel } from '@/components/ProgressPanel'
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { ScrollArea } from '@/components/ui/scroll-area'
import {
  Empty,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
  EmptyDescription,
} from '@/components/ui/empty'
import {
  FileText,
  CheckCircle,
  Loader2,
  AlertTriangle,
  Network,
  BrainCircuit,
  Activity,
  ArrowRight,
} from 'lucide-react'

export function Dashboard() {
  const { documents, activity } = useWorkspace()

  const totalUploaded = documents.length
  const completedDocs = documents.filter((d) => d.status === 'completed')
  const processingDocs = documents.filter(
    (d) =>
      d.status === 'processing' ||
      d.status === 'queued' ||
      d.status === 'uploading' ||
      d.status === 'uploaded',
  )
  const failedDocs = documents.filter((d) => d.status === 'failed')

  const hasCompletedData = completedDocs.length > 0
  const isProcessing = processingDocs.length > 0

  return (
    <div className="space-y-6 pb-12">
      {/* Title & Description */}
      <div>
        <h2 className="text-2xl font-heading tracking-tight sm:text-3xl">
          Research Paper Ingestion
        </h2>
        <p className="text-sm font-base text-muted-foreground mt-1">
          Upload PDF research papers to extract key findings, build concept graphs, and generate cross-paper synthesis.
        </p>
      </div>

      {/* Stat Cards - Harmonious low-intensity pastel accents with hover intensity boost */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        {/* Total Papers: Warm Amber */}
        <Card className="p-4 bg-amber-100 hover:bg-amber-200 border-2 border-border shadow-shadow">
          <div className="flex items-center justify-between">
            <span className="text-xs font-heading uppercase tracking-wide text-foreground/70">Papers</span>
            <div className="flex size-7 items-center justify-center rounded-base border-2 border-border bg-amber-200">
              <FileText className="size-3.5 text-foreground" />
            </div>
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-heading leading-tight">{totalUploaded}</span>
            <span className="text-xs text-foreground/60">in workspace</span>
          </div>
        </Card>

        {/* Processing: Soft Sky */}
        <Card className="p-4 bg-sky-100 hover:bg-sky-200 border-2 border-border shadow-shadow">
          <div className="flex items-center justify-between">
            <span className="text-xs font-heading uppercase tracking-wide text-foreground/70">Processing</span>
            <div className="flex size-7 items-center justify-center rounded-base border-2 border-border bg-sky-200">
              <Loader2 className={`size-3.5 text-foreground ${isProcessing ? 'animate-spin' : ''}`} />
            </div>
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-heading leading-tight">{processingDocs.length}</span>
            <span className="text-xs text-foreground/60">in pipeline</span>
          </div>
        </Card>

        {/* Completed: Soft Mint Emerald */}
        <Card className="p-4 bg-emerald-100 hover:bg-emerald-200 border-2 border-border shadow-shadow">
          <div className="flex items-center justify-between">
            <span className="text-xs font-heading uppercase tracking-wide text-foreground/70">Completed</span>
            <div className="flex size-7 items-center justify-center rounded-base border-2 border-border bg-emerald-200">
              <CheckCircle className="size-3.5 text-foreground" />
            </div>
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-heading leading-tight">{completedDocs.length}</span>
            <span className="text-xs text-foreground/60">indexed</span>
          </div>
        </Card>

        {/* Failed: Soft Rose */}
        <Card className="p-4 bg-rose-100 hover:bg-rose-200 border-2 border-border shadow-shadow">
          <div className="flex items-center justify-between">
            <span className="text-xs font-heading uppercase tracking-wide text-foreground/70">Failed</span>
            <div className="flex size-7 items-center justify-center rounded-base border-2 border-border bg-rose-200">
              <AlertTriangle className="size-3.5 text-foreground" />
            </div>
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-heading leading-tight">{failedDocs.length}</span>
            <span className="text-xs text-foreground/60">errors</span>
          </div>
        </Card>
      </div>

      {/* Upload and Processing Grid */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Upload Card: Subtle Warm Cream */}
        <div className="lg:col-span-6 space-y-4">
          <Card className="bg-amber-50/80 hover:bg-amber-100 border-2 border-border shadow-shadow">
            <CardHeader>
              <CardTitle>Upload Papers</CardTitle>
              <CardDescription>
                Add PDF files to your active research session.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <UploadPanel />
            </CardContent>
          </Card>
        </div>

        {/* Processing Pipeline Card: Subtle Sky Tint */}
        <div className="lg:col-span-6 space-y-4">
          <Card className="bg-sky-50/80 hover:bg-sky-100 border-2 border-border shadow-shadow">
            <CardHeader className="flex flex-row items-center justify-between">
              <div>
                <CardTitle>Processing Pipeline</CardTitle>
                <CardDescription>Live ingestion and extraction status.</CardDescription>
              </div>
              {isProcessing && (
                <Badge variant="neutral" className="gap-1.5 font-medium bg-sky-200 border-2 border-border">
                  <Loader2 className="size-3 animate-spin" />
                  Active
                </Badge>
              )}
            </CardHeader>
            <CardContent>
              <ProgressPanel />
            </CardContent>
          </Card>
        </div>
      </div>

      {/* Knowledge Overview and Research Insights */}
      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        {/* Knowledge Overview Card: Soft Lavender */}
        <Card className="bg-violet-50/90 hover:bg-violet-100 border-2 border-border shadow-shadow">
          <CardHeader>
            <CardTitle>Knowledge Overview</CardTitle>
            <CardDescription>
              Concept nodes, relationships, and taxonomy extracted from papers.
            </CardDescription>
          </CardHeader>
          <CardContent>
            {isProcessing && !hasCompletedData ? (
              <div className="space-y-3 py-2">
                <p className="text-xs font-heading text-muted-foreground">
                  Building graph representation...
                </p>
                <Skeleton className="h-6 w-3/4 bg-white/80" />
                <Skeleton className="h-16 w-full bg-white/80" />
                <Skeleton className="h-6 w-1/2 bg-white/80" />
              </div>
            ) : hasCompletedData ? (
              <div className="space-y-4">
                <div className="rounded-base border-2 border-border bg-white p-4 space-y-2 shadow-sm">
                  <div className="flex items-center justify-between">
                    <span className="font-heading text-sm">Indexed Corpus</span>
                    <Badge variant="neutral" className="bg-violet-100 border-2 border-border">
                      {completedDocs.length} Paper(s)
                    </Badge>
                  </div>
                  <ul className="text-xs space-y-1 list-disc list-inside text-foreground/80">
                    {completedDocs.map((doc) => (
                      <li key={doc.localId} className="truncate">
                        {doc.filename}
                      </li>
                    ))}
                  </ul>
                </div>

                <Button
                  nativeButton={false}
                  variant="neutral"
                  size="sm"
                  render={<Link to="/knowledge-map" />}
                  className="w-full gap-2 bg-violet-200 hover:bg-violet-300 text-foreground border-2 border-border shadow-shadow"
                >
                  <Network className="size-4" />
                  Explore Knowledge Map
                  <ArrowRight className="size-3.5 ml-auto" />
                </Button>
              </div>
            ) : (
              <Empty className="py-8 bg-white/70 border-2 border-dashed border-border">
                <EmptyHeader>
                  <EmptyMedia variant="icon" className="bg-violet-100">
                    <Network className="size-5" />
                  </EmptyMedia>
                  <EmptyTitle>No knowledge mapped yet</EmptyTitle>
                  <EmptyDescription>
                    Complete the processing of at least one research paper to explore the entity graph.
                  </EmptyDescription>
                </EmptyHeader>
              </Empty>
            )}
          </CardContent>
        </Card>

        {/* Research Insights Card: Soft Sage / Mint */}
        <Card className="bg-emerald-50/90 hover:bg-emerald-100 border-2 border-border shadow-shadow">
          <CardHeader>
            <CardTitle>Research Insights</CardTitle>
            <CardDescription>
              Emerging themes, cross-paper comparisons, and critical findings.
            </CardDescription>
          </CardHeader>
          <CardContent>
            {isProcessing && !hasCompletedData ? (
              <div className="space-y-3 py-2">
                <p className="text-xs font-heading text-muted-foreground">
                  Synthesizing key findings...
                </p>
                <Skeleton className="h-6 w-2/3 bg-white/80" />
                <Skeleton className="h-16 w-full bg-white/80" />
                <Skeleton className="h-6 w-4/5 bg-white/80" />
              </div>
            ) : hasCompletedData ? (
              <div className="space-y-4">
                <div className="rounded-base border-2 border-border bg-white p-4 space-y-2 shadow-sm">
                  <span className="font-heading text-sm block">Synthesized Findings</span>
                  <p className="text-xs text-foreground/80 leading-relaxed">
                    Key findings, methodology comparisons, and concept correlations are ready for review.
                  </p>
                </div>

                <Button
                  nativeButton={false}
                  variant="neutral"
                  size="sm"
                  render={<Link to="/research" />}
                  className="w-full gap-2 bg-emerald-200 hover:bg-emerald-300 text-foreground border-2 border-border shadow-shadow"
                >
                  <BrainCircuit className="size-4" />
                  View Research Intelligence
                  <ArrowRight className="size-3.5 ml-auto" />
                </Button>
              </div>
            ) : (
              <Empty className="py-8 bg-white/70 border-2 border-dashed border-border">
                <EmptyHeader>
                  <EmptyMedia variant="icon" className="bg-emerald-100">
                    <BrainCircuit className="size-5" />
                  </EmptyMedia>
                  <EmptyTitle>No insights synthesized</EmptyTitle>
                  <EmptyDescription>
                    Research insights will be automatically generated once documents are internalized.
                  </EmptyDescription>
                </EmptyHeader>
              </Empty>
            )}
          </CardContent>
        </Card>
      </div>

      {/* Recent Activity Card: Soft Warm Tint */}
      <Card className="bg-orange-50/80 hover:bg-orange-100 border-2 border-border shadow-shadow">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Activity className="size-4" />
            Recent Activity
          </CardTitle>
          <CardDescription>
            Chronological audit log of workspace events and operations.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <ScrollArea className="h-44 w-full rounded-base border-2 border-border bg-white p-3 shadow-sm">
            {activity.length === 0 ? (
              <p className="text-xs text-muted-foreground">No recent activity recorded.</p>
            ) : (
              <div className="space-y-2.5">
                {activity.map((item) => (
                  <div
                    key={item.id}
                    className="flex items-start justify-between gap-4 border-b border-border/40 pb-2 last:border-b-0 last:pb-0 text-xs"
                  >
                    <span className="font-base text-foreground leading-snug">{item.text}</span>
                    <time className="shrink-0 text-[11px] text-muted-foreground font-medium">
                      {new Date(item.timestamp).toLocaleTimeString([], {
                        hour: '2-digit',
                        minute: '2-digit',
                        second: '2-digit',
                      })}
                    </time>
                  </div>
                ))}
              </div>
            )}
          </ScrollArea>
        </CardContent>
      </Card>
    </div>
  )
}

export default Dashboard
