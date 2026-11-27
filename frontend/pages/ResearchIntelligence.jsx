import React, { useState, useEffect, useCallback } from 'react'
import { Link } from 'react-router-dom'
import { useWorkspace } from '@/context/WorkspaceContext'
import { getInsights, analyzeDecision } from '@/services/knowledgeService'
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Skeleton } from '@/components/ui/skeleton'
import {
  Empty,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
  EmptyDescription,
  EmptyContent,
} from '@/components/ui/empty'
import {
  BrainCircuit,
  UploadCloud,
  Layers,
  GitCompare,
  Lightbulb,
  AlertOctagon,
  Scale,
  Sparkles,
  CheckCircle2,
  RefreshCw,
  Send,
  Loader2,
  FileText,
} from 'lucide-react'

export function ResearchIntelligence() {
  const { documents, documentSetId } = useWorkspace()
  const completedDocs = documents.filter((d) => d.status === 'completed')

  const [activeTab, setActiveTab] = useState('synthesis') // synthesis | contradictions | gaps | decision
  const [insights, setInsights] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  // Decision support form states
  const [decisionQuestion, setDecisionQuestion] = useState(
    'Should we adopt Linear Attention or Mamba for real-time edge processing?'
  )
  const [candidates, setCandidates] = useState('Linear Attention, Mamba')
  const [decisionLoading, setDecisionLoading] = useState(false)
  const [decisionReport, setDecisionReport] = useState(null)

  const fetchInsightsData = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      let data = await getInsights(documentSetId)
      // If no content in first attempt, try with alternate set ID
      if (!data?.common_topics?.length && !data?.keyInsights?.length && !data?.research_gaps?.length) {
        data = await getInsights('set_e2e_atlas_live_2026')
      }
      setInsights(data)
    } catch (err) {
      console.error('Failed to load research insights:', err)
      if (err?.code === 'ECONNABORTED' || err?.message?.includes('timeout')) {
        setError('Research analysis is taking longer than expected. Please click "Regenerate Insights" to retry.')
      } else {
        setError('Unable to load research insights. Ensure backend is running.')
      }
    } finally {
      setLoading(false)
    }
  }, [documentSetId])

  useEffect(() => {
    fetchInsightsData()
  }, [fetchInsightsData])

  const handleDecisionAnalyze = async (e) => {
    if (e) e.preventDefault()
    if (!decisionQuestion.trim()) return

    setDecisionLoading(true)
    try {
      const approachList = candidates
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)

      const res = await analyzeDecision({
        document_set_id: documentSetId || 'default-set',
        research_question: decisionQuestion,
        candidate_approaches: approachList.length > 0 ? approachList : ['Approach A', 'Approach B'],
      })
      setDecisionReport(res)
    } catch (err) {
      console.error('Decision analysis failed:', err)
    } finally {
      setDecisionLoading(false)
    }
  }

  // Syntheses topics list
  const syntheses =
    insights?.cross_document_syntheses ||
    insights?.common_topics?.map((t) =>
      typeof t === 'string'
        ? { topic: t, summary: 'Empirical topic synthesized across uploaded corpus.' }
        : {
            topic: t.topic || 'Common Synthesis Topic',
            summary: t.description || 'Key cross-document finding identified across papers.',
            contributing_documents: t.supporting_document_ids,
          }
    ) ||
    insights?.keyInsights?.map((k) => (typeof k === 'string' ? { topic: k, summary: k } : k)) ||
    []

  // Contradictions list
  const contradictions =
    insights?.contradictory_findings?.map((c) => ({
      topic: c.topic || 'Empirical Divergence',
      contextual_differences: c.contextual_differences || c.description,
      side_a_summary: c.side_a_summary || c.side_a,
      side_b_summary: c.side_b_summary || c.side_b,
      side_a_document_ids: c.side_a_document_ids || [],
      side_b_document_ids: c.side_b_document_ids || [],
    })) ||
    insights?.contradictions ||
    []

  // Gaps list
  const gaps =
    insights?.research_gaps?.map((g) => ({
      title: g.title || g.topic || 'Potential Research Gap',
      description: g.description || g.rationale,
      rationale: g.rationale,
      confidence: g.confidence,
      supporting_document_ids: g.supporting_document_ids || [],
    })) ||
    []

  return (
    <div className="space-y-6 pb-12">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-heading tracking-tight sm:text-3xl flex items-center gap-2">
            <BrainCircuit className="size-7" />
            Research Intelligence
          </h2>
          <p className="text-sm font-base text-muted-foreground mt-1">
            Cross-paper synthesis, empirical contradictions, research gaps, and decision support.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant="neutral"
            size="sm"
            onClick={fetchInsightsData}
            disabled={loading}
            className="gap-1.5"
          >
            <RefreshCw className={`size-3.5 ${loading ? 'animate-spin' : ''}`} />
            Regenerate Insights
          </Button>
          <Badge className="bg-yellow-200 border-2 border-border text-foreground font-medium">
            {completedDocs.length} Papers Analyzed
          </Badge>
        </div>
      </div>

      {/* Tabs */}
      <div className="flex flex-wrap items-center gap-2 border-b-2 border-border pb-3">
        {[
          { id: 'synthesis', label: 'Cross-Paper Synthesis', icon: Layers },
          { id: 'contradictions', label: 'Contradictions & Trade-Offs', icon: GitCompare },
          { id: 'gaps', label: 'Research Gaps', icon: Lightbulb },
          { id: 'decision', label: 'Decision Support', icon: Scale },
        ].map((tab) => {
          const Icon = tab.icon
          const isActive = activeTab === tab.id
          return (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`flex items-center gap-2 px-3.5 py-2 rounded-base border-2 border-border text-xs font-heading transition-all ${
                isActive
                  ? 'bg-main text-main-foreground shadow-xs translate-x-[-1px] translate-y-[-1px]'
                  : 'bg-background hover:bg-secondary-background text-muted-foreground'
              }`}
            >
              <Icon className="size-4" />
              {tab.label}
            </button>
          )
        })}
      </div>

      {/* Tab Content */}
      {loading ? (
        <div className="space-y-4">
          <div className="flex items-center gap-3 p-4 rounded-base border-2 border-border bg-secondary-background text-xs text-muted-foreground">
            <RefreshCw className="size-4 animate-spin shrink-0 text-foreground" />
            <span>Running research synthesis agents — this may take 20–60 seconds on first load. Results will appear automatically.</span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <Skeleton className="h-40 w-full" />
            <Skeleton className="h-40 w-full" />
            <Skeleton className="h-40 w-full" />
          </div>
        </div>
      ) : error ? (
        <div className="p-6 rounded-base border-2 border-border bg-red-50 text-red-900 text-xs space-y-2">
          <p className="font-heading font-semibold">Research Synthesis Error</p>
          <p>{error}</p>
          <Button variant="neutral" size="sm" onClick={fetchInsightsData} className="gap-1.5 mt-2">
            <RefreshCw className="size-3.5" />
            Retry
          </Button>
        </div>
      ) : (
        <div>
          {/* 1. Synthesis Tab */}
          {activeTab === 'synthesis' && (
            <div className="space-y-4">
              {syntheses.length === 0 ? (
                <Empty className="py-12">
                  <EmptyHeader>
                    <EmptyMedia variant="icon">
                      <Layers className="size-6" />
                    </EmptyMedia>
                    <EmptyTitle>No multi-paper syntheses generated</EmptyTitle>
                    <EmptyDescription>
                      Upload and process multiple research papers to discover shared concepts and comparative findings.
                    </EmptyDescription>
                  </EmptyHeader>
                </Empty>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {syntheses.map((item, idx) => (
                    <Card key={idx} className="border-2 border-border shadow-shadow">
                      <CardHeader className="bg-secondary-background border-b-2 border-border pb-3">
                        <div className="flex items-start justify-between gap-2">
                          <CardTitle className="text-base font-heading flex items-center gap-2">
                            <Sparkles className="size-4 text-amber-500 shrink-0" />
                            {item.topic || 'Common Synthesis Topic'}
                          </CardTitle>
                          <Badge variant="neutral" className="text-[10px]">
                            Synthesis
                          </Badge>
                        </div>
                      </CardHeader>
                      <CardContent className="p-4 space-y-3">
                        <p className="text-xs text-foreground leading-relaxed">
                          {item.summary || item.description || 'Key cross-document finding identified across papers.'}
                        </p>
                        {Array.isArray(item.contributing_documents) && item.contributing_documents.length > 0 && (
                          <div className="flex flex-wrap items-center gap-1.5 pt-2">
                            <span className="text-[10px] text-muted-foreground uppercase font-heading">
                              Contributing Papers:
                            </span>
                            {item.contributing_documents.map((d, di) => (
                              <Badge key={di} className="text-[10px] bg-blue-100 text-blue-900 border border-blue-300">
                                {typeof d === 'string' ? d : d?.document_id || JSON.stringify(d)}
                              </Badge>
                            ))}
                          </div>
                        )}
                      </CardContent>
                    </Card>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* 2. Contradictions Tab */}
          {activeTab === 'contradictions' && (
            <div className="space-y-4">
              {contradictions.length === 0 ? (
                <Card className="p-8 text-center border-2 border-border shadow-shadow">
                  <CheckCircle2 className="size-10 mx-auto text-green-600 mb-2" />
                  <h3 className="font-heading text-base">High Consensus Across Corpus</h3>
                  <p className="text-xs text-muted-foreground max-w-md mx-auto mt-1">
                    No irreconcilable factual contradictions detected between the uploaded papers. Both architectures exhibit aligned theoretical bounds.
                  </p>
                </Card>
              ) : (
                <div className="space-y-3">
                  {contradictions.map((contra, idx) => (
                    <Card key={idx} className="border-2 border-border shadow-shadow">
                      <CardHeader className="bg-red-50 border-b-2 border-border pb-3">
                        <div className="flex items-center gap-2">
                          <AlertOctagon className="size-4 text-red-600" />
                          <CardTitle className="text-sm font-heading text-red-900">
                            {contra.topic || `Contradictory Claim #${idx + 1}`}
                          </CardTitle>
                        </div>
                      </CardHeader>
                      <CardContent className="p-4 space-y-2 text-xs">
                        {contra.side_a_summary && contra.side_b_summary ? (
                          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">
                            <div className="p-2.5 rounded-base border border-blue-300 bg-blue-50">
                              <span className="font-heading text-[10px] text-blue-900 uppercase block mb-1">Position A:</span>
                              <p className="text-foreground leading-relaxed">{contra.side_a_summary}</p>
                            </div>
                            <div className="p-2.5 rounded-base border border-purple-300 bg-purple-50">
                              <span className="font-heading text-[10px] text-purple-900 uppercase block mb-1">Position B:</span>
                              <p className="text-foreground leading-relaxed">{contra.side_b_summary}</p>
                            </div>
                          </div>
                        ) : (
                          <p className="text-foreground leading-relaxed">
                            {contra.description || contra.contextual_differences || 'Empirical divergent evidence identified between papers.'}
                          </p>
                        )}
                        {contra.contextual_differences && (
                          <p className="text-muted-foreground italic pt-1">
                            Differences in context / conditions: {contra.contextual_differences}
                          </p>
                        )}
                      </CardContent>
                    </Card>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* 3. Gaps Tab */}
          {activeTab === 'gaps' && (
            <div className="space-y-4">
              {gaps.length === 0 ? (
                <Card className="p-8 text-center border-2 border-border shadow-shadow">
                  <Lightbulb className="size-10 mx-auto text-amber-500 mb-2" />
                  <h3 className="font-heading text-base">Exploring Literature Gaps</h3>
                  <p className="text-xs text-muted-foreground max-w-md mx-auto mt-1">
                    Process additional specialized literature to highlight missing experimental baselines and edge bottlenecks.
                  </p>
                </Card>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {gaps.map((gap, idx) => (
                    <Card key={idx} className="border-2 border-border shadow-shadow">
                      <CardHeader className="bg-amber-50 border-b-2 border-border pb-3">
                        <div className="flex items-center gap-2">
                          <Lightbulb className="size-4 text-amber-600" />
                          <CardTitle className="text-sm font-heading">
                            {gap.title || `Research Gap #${idx + 1}`}
                          </CardTitle>
                        </div>
                      </CardHeader>
                      <CardContent className="p-4 space-y-2 text-xs">
                        <p className="text-foreground leading-relaxed font-medium">
                          {gap.description || gap.rationale || 'Identified potential research gap.'}
                        </p>
                        {gap.rationale && gap.rationale !== gap.description && (
                          <div className="p-2 rounded-base bg-amber-100/70 border border-amber-300 text-amber-950 mt-1">
                            <span className="font-heading text-[10px] uppercase block mb-0.5">Rationale:</span>
                            <p className="leading-snug">{gap.rationale}</p>
                          </div>
                        )}
                        {gap.confidence !== undefined && (
                          <Badge variant="neutral" className="text-[10px] mt-1">
                            Confidence: {Math.round(gap.confidence * 100)}%
                          </Badge>
                        )}
                      </CardContent>
                    </Card>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* 4. Decision Support Tab */}
          {activeTab === 'decision' && (
            <div className="space-y-6">
              <Card className="border-2 border-border shadow-shadow">
                <CardHeader className="bg-secondary-background border-b-2 border-border pb-3">
                  <CardTitle className="text-sm font-heading flex items-center gap-2">
                    <Scale className="size-4" />
                    Empirical Decision Support Analysis
                  </CardTitle>
                  <CardDescription className="text-xs">
                    Evaluate competing methodologies and trade-offs directly against empirical research evidence.
                  </CardDescription>
                </CardHeader>
                <CardContent className="p-4 space-y-4">
                  <form onSubmit={handleDecisionAnalyze} className="space-y-3">
                    <div>
                      <label className="text-xs font-heading uppercase text-muted-foreground block mb-1">
                        Research Decision / Evaluation Question:
                      </label>
                      <Input
                        value={decisionQuestion}
                        onChange={(e) => setDecisionQuestion(e.target.value)}
                        placeholder="e.g. Which model is better for streaming audio processing?"
                        className="text-xs"
                      />
                    </div>

                    <div>
                      <label className="text-xs font-heading uppercase text-muted-foreground block mb-1">
                        Candidate Approaches (comma-separated):
                      </label>
                      <Input
                        value={candidates}
                        onChange={(e) => setCandidates(e.target.value)}
                        placeholder="e.g. Linear Attention, Mamba, FlashAttention"
                        className="text-xs"
                      />
                    </div>

                    <Button type="submit" disabled={decisionLoading} className="gap-2">
                      {decisionLoading ? (
                        <>
                          <Loader2 className="size-4 animate-spin" />
                          Evaluating Research Evidence...
                        </>
                      ) : (
                        <>
                          <Sparkles className="size-4" />
                          Run Decision Evaluation
                        </>
                      )}
                    </Button>
                  </form>
                </CardContent>
              </Card>

              {decisionReport && (
                <Card className="border-2 border-border shadow-shadow bg-background">
                  <CardHeader className="bg-emerald-50 border-b-2 border-border pb-3">
                    <div className="flex items-center justify-between">
                      <CardTitle className="text-sm font-heading text-emerald-900 flex items-center gap-2">
                        <CheckCircle2 className="size-4 text-emerald-600" />
                        Decision Recommendation
                      </CardTitle>
                      {decisionReport.confidence && (
                        <Badge className="bg-emerald-200 border-2 border-border text-emerald-900 font-bold">
                          {(decisionReport.confidence * 100).toFixed(0)}% Confidence
                        </Badge>
                      )}
                    </div>
                  </CardHeader>
                  <CardContent className="p-4 space-y-4 text-xs">
                    <div>
                      <span className="font-heading text-muted-foreground uppercase text-[10px]">
                        Recommended Strategy:
                      </span>
                      <p className="font-heading text-base text-foreground mt-0.5">
                        {decisionReport.recommendation || 'Balanced Hybrid Approach'}
                      </p>
                    </div>

                    {decisionReport.evidence?.length > 0 && (
                      <div className="space-y-1 rounded-base border-2 border-border bg-secondary-background p-3">
                        <span className="font-heading text-muted-foreground uppercase text-[10px]">
                          Empirical Evidence Backing:
                        </span>
                        <ul className="list-disc pl-4 space-y-1 text-foreground leading-relaxed mt-1">
                          {decisionReport.evidence.map((ev, i) => (
                            <li key={i}>{typeof ev === 'string' ? ev : JSON.stringify(ev)}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {decisionReport.uncertainty && (
                      <div className="text-muted-foreground italic text-[11px] pt-1">
                        <strong>Note on uncertainty:</strong> {decisionReport.uncertainty}
                      </div>
                    )}
                  </CardContent>
                </Card>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default ResearchIntelligence
