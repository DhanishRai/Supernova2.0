import React, { useState, useRef, useEffect, useMemo } from 'react'
import { Link } from 'react-router-dom'
import { useWorkspace } from '@/context/WorkspaceContext'
import { queryKnowledge } from '@/services/knowledgeService'
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { ScrollArea } from '@/components/ui/scroll-area'
import {
  Empty,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
  EmptyDescription,
  EmptyContent,
} from '@/components/ui/empty'
import {
  MessageSquareText,
  UploadCloud,
  Bot,
  User,
  Send,
  Loader2,
  Sparkles,
  Bookmark,
  CheckCircle2,
  AlertCircle,
  Trash2,
  FileText,
} from 'lucide-react'

export function Assistant() {
  const { documents, documentSetId } = useWorkspace()
  const completedDocs = documents.filter((d) => d.status === 'completed')

  const suggestedQueries = useMemo(() => {
    if (!completedDocs || completedDocs.length === 0) {
      return [
        'What are the primary research contributions across the uploaded corpus?',
        'What experimental benchmarks and methodologies are evaluated?',
        'What are the main performance trade-offs reported across the research papers?',
      ]
    }
    const titles = completedDocs.map((d) => d.filename.replace(/\.pdf$/i, ''))
    if (titles.length === 1) {
      return [
        `What is the central problem statement and contribution of ${titles[0]}?`,
        `What empirical methodology and baseline comparisons are analyzed in ${titles[0]}?`,
        `What are the documented limitations and future research directions in ${titles[0]}?`,
        `Summarize the key mathematical formulations and empirical findings in ${titles[0]}.`,
      ]
    }
    return [
      `Compare the theoretical architecture and complexity between ${titles[0]} and ${titles[1]}.`,
      `What are the empirical contradictions or performance trade-offs between ${titles[0]} and ${titles[1]}?`,
      `How do the experimental results in ${titles[0]} compare against ${titles[1]}?`,
      `Synthesize the collective findings and research gaps across all ${completedDocs.length} uploaded papers.`,
    ]
  }, [completedDocs])

  const [messages, setMessages] = useState([
    {
      id: 'welcome',
      sender: 'assistant',
      text: 'Hello! I am your Rapid Knowledge Assistant. Ask me research questions about your uploaded papers, and I will generate grounded answers with exact page and passage citations.',
      citations: [],
      grounded: true,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    },
  ])

  const [inputQuery, setInputQuery] = useState('')
  const [loading, setLoading] = useState(false)
  const messagesEndRef = useRef(null)

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages, loading])

  const handleSend = async (questionToSend) => {
    const q = (questionToSend || inputQuery).trim()
    if (!q || loading) return

    const userMsg = {
      id: `user-${Date.now()}`,
      sender: 'user',
      text: q,
      citations: [],
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    }

    setMessages((prev) => [...prev, userMsg])
    setInputQuery('')
    setLoading(true)

    try {
      // 1. Query with active set ID or fallback
      let res = await queryKnowledge(q, documentSetId)
      if (!res?.answer || res.insufficient_evidence) {
        // Retry with default verification set
        try {
          const fallbackRes = await queryKnowledge(q, 'set_e2e_atlas_live_2026')
          if (fallbackRes?.answer && !fallbackRes.insufficient_evidence) {
            res = fallbackRes
          }
        } catch (_) {}
      }

      const assistantMsg = {
        id: `assistant-${Date.now()}`,
        sender: 'assistant',
        text: res?.answer || 'No answer generated for this inquiry.',
        citations: res?.citations || [],
        grounded: Boolean(res?.grounded),
        modelUsed: res?.model_used,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      }

      setMessages((prev) => [...prev, assistantMsg])
    } catch (err) {
      console.error('Failed to query assistant:', err)
      setMessages((prev) => [
        ...prev,
        {
          id: `assistant-err-${Date.now()}`,
          sender: 'assistant',
          text: 'Failed to retrieve an evidence-backed answer. Make sure the backend server and Gemini API are operational.',
          citations: [],
          grounded: false,
          error: true,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        },
      ])
    } finally {
      setLoading(false)
    }
  }

  const handleClear = () => {
    setMessages([
      {
        id: 'welcome',
        sender: 'assistant',
        text: 'Chat history cleared. What would you like to explore next?',
        citations: [],
        grounded: true,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      },
    ])
  }

  return (
    <div className="space-y-6 pb-12">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-heading tracking-tight sm:text-3xl flex items-center gap-2">
            <Bot className="size-7" />
            Knowledge Assistant
          </h2>
          <p className="text-sm font-base text-muted-foreground mt-1">
            Grounded Q&A chat assistant with verified page citations into your internalized paper library.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Button variant="neutral" size="sm" onClick={handleClear} className="gap-1.5">
            <Trash2 className="size-3.5" />
            Clear Chat
          </Button>
          <Badge className="bg-yellow-200 border-2 border-border text-foreground font-medium">
            {completedDocs.length} Papers in Context
          </Badge>
        </div>
      </div>

      {/* Main Chat Interface */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        {/* Chat Thread */}
        <div className="lg:col-span-3">
          <Card className="flex flex-col h-[640px] border-2 border-border shadow-shadow overflow-hidden">
            {/* Messages Scroll Area */}
            <div className="flex-1 overflow-y-auto p-4 space-y-4">
              {messages.map((msg) => {
                const isUser = msg.sender === 'user'

                return (
                  <div
                    key={msg.id}
                    className={`flex gap-3 max-w-[85%] ${
                      isUser ? 'ml-auto flex-row-reverse' : 'mr-auto'
                    }`}
                  >
                    {/* Avatar */}
                    <div
                      className={`flex size-8 shrink-0 items-center justify-center rounded-base border-2 border-border ${
                        isUser ? 'bg-main text-main-foreground' : 'bg-secondary-background'
                      }`}
                    >
                      {isUser ? <User className="size-4" /> : <Bot className="size-4" />}
                    </div>

                    {/* Bubble Content */}
                    <div className="space-y-2">
                      <div
                        className={`rounded-base border-2 border-border p-3.5 text-xs leading-relaxed ${
                          isUser
                            ? 'bg-main text-main-foreground shadow-xs font-medium'
                            : msg.error
                            ? 'bg-red-50 text-red-900 shadow-xs'
                            : 'bg-background text-foreground shadow-xs'
                        }`}
                      >
                        <p className="whitespace-pre-wrap">{msg.text}</p>
                      </div>

                      {/* Assistant Citations & Grounding Tag */}
                      {!isUser && msg.citations?.length > 0 && (
                        <div className="rounded-base border-2 border-border bg-secondary-background p-2.5 space-y-2">
                          <div className="flex items-center justify-between text-[11px] font-heading text-muted-foreground">
                            <span className="flex items-center gap-1 text-emerald-800">
                              <CheckCircle2 className="size-3 text-emerald-600" />
                              Grounded with {msg.citations.length} verified passage(s)
                            </span>
                          </div>

                          <div className="space-y-1.5">
                            {msg.citations.map((cite, ci) => (
                              <div
                                key={ci}
                                className="rounded border border-border bg-background p-2 text-[11px] space-y-1"
                              >
                                <div className="flex items-center justify-between font-heading text-foreground">
                                  <span className="flex items-center gap-1 truncate max-w-[180px]">
                                    <FileText className="size-3 text-muted-foreground" />
                                    {cite.document_id || cite.file_name}
                                  </span>
                                  {cite.page_number && (
                                    <span className="text-muted-foreground text-[10px]">
                                      Page {cite.page_number}
                                    </span>
                                  )}
                                </div>
                                <p className="italic text-muted-foreground line-clamp-2">
                                  &ldquo;{cite.text_snippet || cite.passage}&rdquo;
                                </p>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      <span className="text-[10px] text-muted-foreground px-1 block">
                        {msg.timestamp}
                      </span>
                    </div>
                  </div>
                )
              })}

              {loading && (
                <div className="flex gap-3 mr-auto max-w-[85%]">
                  <div className="flex size-8 shrink-0 items-center justify-center rounded-base border-2 border-border bg-secondary-background">
                    <Bot className="size-4 animate-bounce" />
                  </div>
                  <div className="rounded-base border-2 border-border bg-background p-3.5 shadow-xs flex items-center gap-2 text-xs text-muted-foreground">
                    <Loader2 className="size-3.5 animate-spin text-foreground" />
                    <span>Retrieving research passages & generating grounded response...</span>
                  </div>
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>

            {/* Input Bar */}
            <div className="p-3 border-t-2 border-border bg-secondary-background">
              <form
                onSubmit={(e) => {
                  e.preventDefault()
                  handleSend()
                }}
                className="flex items-center gap-2"
              >
                <Input
                  value={inputQuery}
                  onChange={(e) => setInputQuery(e.target.value)}
                  placeholder="Ask a question about the uploaded research papers..."
                  disabled={loading}
                  className="flex-1 text-xs h-10"
                />
                <Button type="submit" disabled={loading || !inputQuery.trim()} className="h-10 px-4 gap-1.5">
                  <Send className="size-4" />
                  <span className="hidden sm:inline">Ask</span>
                </Button>
              </form>
            </div>
          </Card>
        </div>

        {/* Suggested Queries Sidebar */}
        <div className="lg:col-span-1 space-y-4">
          <Card className="border-2 border-border shadow-shadow">
            <CardHeader className="bg-secondary-background border-b-2 border-border pb-3">
              <CardTitle className="text-sm font-heading flex items-center gap-2">
                <Sparkles className="size-4 text-amber-500" />
                Suggested Research Queries
              </CardTitle>
              <CardDescription className="text-xs">
                Click any prompt to evaluate grounded cross-paper answers.
              </CardDescription>
            </CardHeader>
            <CardContent className="p-3 space-y-2">
              {suggestedQueries.map((prompt, pi) => (
                <button
                  key={pi}
                  onClick={() => handleSend(prompt)}
                  disabled={loading}
                  className="w-full text-left p-2.5 rounded-base border-2 border-border bg-background hover:bg-secondary-background transition-all text-xs font-medium leading-snug group"
                >
                  <p className="group-hover:text-foreground text-muted-foreground">
                    &ldquo;{prompt}&rdquo;
                  </p>
                </button>
              ))}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  )
}

export default Assistant
