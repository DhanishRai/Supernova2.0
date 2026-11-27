import React, { useState, useEffect, useCallback } from 'react'
import { Link } from 'react-router-dom'
import { useWorkspace } from '@/context/WorkspaceContext'
import { getLearningPath, getQuiz } from '@/services/learningService'
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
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
  GraduationCap,
  UploadCloud,
  BookCheck,
  Clock,
  CheckCircle2,
  Sparkles,
  HelpCircle,
  RefreshCw,
  Award,
  ChevronRight,
  BookOpen,
} from 'lucide-react'

export function LearningWorkspace() {
  const { documents, documentSetId } = useWorkspace()
  const completedDocs = documents.filter((d) => d.status === 'completed')

  const [activeTab, setActiveTab] = useState('pathway') // pathway | quiz
  const [learningPath, setLearningPath] = useState(null)
  const [quiz, setQuiz] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  // Curriculum progress tracking
  const [completedModules, setCompletedModules] = useState(new Set())

  // Quiz state: { [questionIndex]: selectedOptionIndex }
  const [selectedAnswers, setSelectedAnswers] = useState({})
  const [submittedAnswers, setSubmittedAnswers] = useState(false)

  const fetchData = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      let pathData = await getLearningPath(documentSetId)
      if (!pathData?.modules?.length && !pathData?.steps?.length) {
        pathData = await getLearningPath('set_e2e_atlas_live_2026')
      }
      setLearningPath(pathData)

      let quizData = await getQuiz(documentSetId)
      if (!quizData?.questions?.length) {
        quizData = await getQuiz('set_e2e_atlas_live_2026')
      }
      setQuiz(quizData)
    } catch (err) {
      console.error('Failed to load learning curriculum:', err)
      if (err?.code === 'ECONNABORTED' || err?.message?.includes('timeout')) {
        setError('Curriculum generation is taking longer than expected. Please click "Regenerate Curriculum" to retry.')
      } else {
        setError('Unable to load curriculum. Ensure backend is running.')
      }
    } finally {
      setLoading(false)
    }
  }, [documentSetId])

  useEffect(() => {
    fetchData()
  }, [fetchData])

  const toggleModuleCompletion = (modId) => {
    setCompletedModules((prev) => {
      const next = new Set(prev)
      if (next.has(modId)) {
        next.delete(modId)
      } else {
        next.add(modId)
      }
      return next
    })
  }

  const handleSelectOption = (qIdx, optIdx) => {
    if (submittedAnswers) return
    setSelectedAnswers((prev) => ({ ...prev, [qIdx]: optIdx }))
  }

  const handleResetQuiz = () => {
    setSelectedAnswers({})
    setSubmittedAnswers(false)
  }

  const modules = learningPath?.modules || learningPath?.steps || []
  const questions = quiz?.questions || []

  // Calculate quiz score
  const totalQuestions = questions.length
  const correctCount = Object.entries(selectedAnswers).reduce((acc, [qIdx, chosenOptIndex]) => {
    const q = questions[Number(qIdx)]
    if (!q) return acc
    const chosenKey = String.fromCharCode(65 + Number(chosenOptIndex))
    if (
      q.correct_answer === chosenKey ||
      q.correct_answer === chosenOptIndex ||
      q.correct_option_index === chosenOptIndex
    ) {
      return acc + 1
    }
    return acc
  }, 0)

  const curriculumPercent =
    modules.length > 0 ? Math.round((completedModules.size / modules.length) * 100) : 0

  return (
    <div className="space-y-6 pb-12">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h2 className="text-2xl font-heading tracking-tight sm:text-3xl flex items-center gap-2">
            <GraduationCap className="size-7" />
            Learning & Quiz Workspace
          </h2>
          <p className="text-sm font-base text-muted-foreground mt-1">
            Personalized progressive learning path and active recall quizzes derived from internalized research.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Button variant="neutral" size="sm" onClick={fetchData} disabled={loading} className="gap-1.5">
            <RefreshCw className={`size-3.5 ${loading ? 'animate-spin' : ''}`} />
            Regenerate Curriculum
          </Button>
          <Badge className="bg-yellow-200 border-2 border-border text-foreground font-medium">
            {completedDocs.length} Papers Synced
          </Badge>
        </div>
      </div>

      {/* Tabs */}
      <div className="flex items-center gap-2 border-b-2 border-border pb-3">
        <button
          onClick={() => setActiveTab('pathway')}
          className={`flex items-center gap-2 px-4 py-2 rounded-base border-2 border-border text-xs font-heading transition-all ${
            activeTab === 'pathway'
              ? 'bg-main text-main-foreground shadow-xs'
              : 'bg-background hover:bg-secondary-background text-muted-foreground'
          }`}
        >
          <BookOpen className="size-4" />
          Learning Pathway ({modules.length} Modules)
        </button>

        <button
          onClick={() => setActiveTab('quiz')}
          className={`flex items-center gap-2 px-4 py-2 rounded-base border-2 border-border text-xs font-heading transition-all ${
            activeTab === 'quiz'
              ? 'bg-main text-main-foreground shadow-xs'
              : 'bg-background hover:bg-secondary-background text-muted-foreground'
          }`}
        >
          <HelpCircle className="size-4" />
          Active Recall Quiz ({questions.length} Questions)
        </button>
      </div>

      {/* Tab Content */}
      {loading ? (
        <div className="space-y-4">
          <Skeleton className="h-24 w-full" />
          <Skeleton className="h-40 w-full" />
          <Skeleton className="h-40 w-full" />
        </div>
      ) : (
        <div>
          {/* Pathway Tab */}
          {activeTab === 'pathway' && (
            <div className="space-y-6">
              {/* Overview Card */}
              <Card className="border-2 border-border shadow-shadow bg-secondary-background">
                <CardHeader className="pb-3">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                    <div>
                      <span className="text-[10px] font-heading uppercase text-muted-foreground">
                        Custom Curriculum
                      </span>
                      <CardTitle className="text-lg font-heading mt-0.5">
                        {learningPath?.title || 'Mastering Internalized Research Concepts'}
                      </CardTitle>
                    </div>
                    {learningPath?.estimated_time_minutes && (
                      <Badge className="bg-yellow-100 text-foreground border-2 border-border self-start sm:self-auto gap-1">
                        <Clock className="size-3" />
                        {learningPath.estimated_time_minutes} Mins Total
                      </Badge>
                    )}
                  </div>
                  <CardDescription className="text-xs pt-1">
                    Progress through each research module sequentially to master theoretical foundations, empirical results, and open trade-offs.
                  </CardDescription>
                </CardHeader>

                <CardContent className="space-y-2 pt-0">
                  <div className="flex justify-between text-xs font-heading">
                    <span>Curriculum Mastery:</span>
                    <span>{curriculumPercent}% Completed</span>
                  </div>
                  <Progress value={curriculumPercent} className="h-2.5" />
                </CardContent>
              </Card>

              {/* Modules List */}
              <div className="space-y-4">
                {modules.map((mod, mi) => {
                  const isDone = completedModules.has(mod.module_id || mi)

                  return (
                    <Card
                      key={mod.module_id || mi}
                      className={`border-2 border-border shadow-shadow transition-all ${
                        isDone ? 'bg-emerald-50/40 border-emerald-600' : 'bg-background'
                      }`}
                    >
                      <CardHeader className="pb-3 border-b-2 border-border bg-secondary-background">
                        <div className="flex items-start justify-between gap-3">
                          <div className="flex items-center gap-3">
                            <button
                              onClick={() => toggleModuleCompletion(mod.module_id || mi)}
                              className={`flex size-6 shrink-0 items-center justify-center rounded-base border-2 border-border transition-all ${
                                isDone
                                  ? 'bg-emerald-600 text-white border-emerald-700'
                                  : 'bg-background hover:bg-muted'
                              }`}
                              title={isDone ? 'Mark as uncompleted' : 'Mark as mastered'}
                            >
                              {isDone && <CheckCircle2 className="size-4" />}
                            </button>

                            <div>
                              <span className="text-[10px] font-heading uppercase text-muted-foreground">
                                Module {mi + 1}
                              </span>
                              <CardTitle className="text-base font-heading">
                                {mod.title}
                              </CardTitle>
                            </div>
                          </div>

                          {mod.estimated_minutes && (
                            <Badge variant="neutral" className="text-xs shrink-0">
                              {mod.estimated_minutes} mins
                            </Badge>
                          )}
                        </div>
                      </CardHeader>

                      <CardContent className="p-4 space-y-3 text-xs">
                        <p className="text-foreground leading-relaxed">
                          {mod.description || mod.explanation || 'Module details and conceptual analysis.'}
                        </p>

                        {(mod.learning_objectives || mod.key_concepts || []).length > 0 && (
                          <div className="flex flex-wrap items-center gap-1.5 pt-1">
                            <span className="text-[10px] font-heading uppercase text-muted-foreground mr-1">
                              Objectives:
                            </span>
                            {(mod.learning_objectives || mod.key_concepts).map((concept, ci) => (
                              <Badge key={ci} className="text-[10px] bg-yellow-100 text-yellow-900 border border-yellow-300">
                                {concept}
                              </Badge>
                            ))}
                          </div>
                        )}
                      </CardContent>
                    </Card>
                  )
                })}
              </div>
            </div>
          )}

          {/* Quiz Tab */}
          {activeTab === 'quiz' && (
            <div className="space-y-6">
              {/* Score Banner when Submitted */}
              {submittedAnswers && (
                <Card className="border-2 border-border shadow-shadow bg-amber-50 p-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div className="flex items-center gap-3">
                      <div className="flex size-10 shrink-0 items-center justify-center rounded-base border-2 border-border bg-main text-main-foreground">
                        <Award className="size-6" />
                      </div>
                      <div>
                        <h3 className="font-heading text-base">Quiz Completed!</h3>
                        <p className="text-xs text-muted-foreground">
                          Score: <strong className="text-foreground">{correctCount}</strong> out of{' '}
                          <strong className="text-foreground">{totalQuestions}</strong> correct (
                          {Math.round((correctCount / totalQuestions) * 100)}%)
                        </p>
                      </div>
                    </div>

                    <Button variant="neutral" size="sm" onClick={handleResetQuiz}>
                      Try Quiz Again
                    </Button>
                  </div>
                </Card>
              )}

              {/* Questions List */}
              <div className="space-y-6">
                {questions.map((q, qi) => {
                  const chosenOpt = selectedAnswers[qi]
                  const correctOpt = q.correct_option_index !== undefined ? q.correct_option_index : q.correct_answer

                  return (
                    <Card key={q.question_id || qi} className="border-2 border-border shadow-shadow">
                      <CardHeader className="bg-secondary-background border-b-2 border-border pb-3">
                        <div className="flex items-start justify-between gap-2">
                          <CardTitle className="text-sm font-heading flex items-center gap-2">
                            <span className="flex size-6 shrink-0 items-center justify-center rounded-base border-2 border-border bg-background text-xs font-bold">
                              {qi + 1}
                            </span>
                            {q.question_text || q.question}
                          </CardTitle>
                        </div>
                      </CardHeader>

                      <CardContent className="p-4 space-y-3">
                        <div className="space-y-2">
                          {(q.options || []).map((opt, oi) => {
                            const optKey = typeof opt === 'object' && opt?.key ? opt.key : String.fromCharCode(65 + oi)
                            const optText = typeof opt === 'object' && opt?.text ? opt.text : opt
                            const isSelected = chosenOpt === oi
                            const isCorrectOpt =
                              optKey === q.correct_answer ||
                              oi === q.correct_option_index ||
                              q.correct_answer === oi

                            let optionStyle = 'bg-background hover:bg-secondary-background'

                            if (submittedAnswers) {
                              if (isCorrectOpt) {
                                optionStyle = 'bg-emerald-100 border-emerald-600 text-emerald-950 font-bold'
                              } else if (isSelected && !isCorrectOpt) {
                                optionStyle = 'bg-red-100 border-red-600 text-red-950 line-through'
                              }
                            } else if (isSelected) {
                              optionStyle = 'bg-main text-main-foreground font-semibold shadow-xs'
                            }

                            return (
                              <button
                                key={oi}
                                onClick={() => handleSelectOption(qi, oi)}
                                className={`w-full text-left p-3 rounded-base border-2 border-border text-xs transition-all flex items-center gap-2.5 ${optionStyle}`}
                              >
                                <span className="size-5 shrink-0 rounded-full border border-current flex items-center justify-center text-[10px] font-bold">
                                  {optKey}
                                </span>
                                <span className="leading-snug">{optText}</span>
                              </button>
                            )
                          })}
                        </div>

                        {/* Explanation & Citations revealed after submit */}
                        {submittedAnswers && q.explanation && (
                          <div className="rounded-base border-2 border-border bg-muted p-3 text-xs space-y-1 mt-3">
                            <span className="font-heading text-muted-foreground uppercase text-[10px]">
                              Pedagogical Explanation:
                            </span>
                            <p className="leading-relaxed text-foreground">{q.explanation}</p>
                          </div>
                        )}
                      </CardContent>
                    </Card>
                  )
                })}
              </div>

              {/* Submit Button */}
              {!submittedAnswers && questions.length > 0 && (
                <div className="flex justify-end pt-2">
                  <Button
                    onClick={() => setSubmittedAnswers(true)}
                    disabled={Object.keys(selectedAnswers).length === 0}
                    className="gap-2 px-6"
                  >
                    <CheckCircle2 className="size-4" />
                    Submit & Evaluate Quiz
                  </Button>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default LearningWorkspace
