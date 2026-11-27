import { api, USE_MOCK, delay } from './api'
import mockGraph from '@/mocks/mockGraph'
import mockInsights from '@/mocks/mockInsights'
import mockAnswers from '@/mocks/mockAnswers'

/**
 * Fetch knowledge graph representation
 * @param {string} [documentSetId='default-set']
 * @returns {Promise<{ nodes: Array, edges: Array }>}
 */
export async function getGraph(documentSetId = 'default-set') {
  if (USE_MOCK) {
    await delay(300)
    return {
      nodes: [],
      edges: [],
      documentSetId,
      ...mockGraph,
    }
  }

  const response = await api.get(`/api/knowledge/graph`, {
    params: { document_set_id: documentSetId },
  })
  return response.data
}

/**
 * Query the knowledge base / assistant
 * @param {string} query
 * @param {string} [documentSetId='default-set']
 * @returns {Promise<{ answer: string, sources: Array }>}
 */
export async function queryKnowledge(query, documentSetId = 'default-set') {
  if (USE_MOCK) {
    await delay(500)
    return {
      answer: 'Mock response: Knowledge assistant query is stubbed for Phase 4.',
      sources: [],
      query,
      ...mockAnswers,
    }
  }

  const response = await api.post(`/api/knowledge/query`, {
    query,
    document_set_id: documentSetId,
  })
  return response.data
}

/**
 * Generate synthesis insights across processed documents
 * @param {string} [documentSetId='default-set']
 * @returns {Promise<{ keyInsights: Array, contradictions: Array, trends: Array }>}
 */
export async function getInsights(documentSetId = 'default-set') {
  if (USE_MOCK) {
    await delay(400)
    return {
      keyInsights: [],
      contradictions: [],
      trends: [],
      ...mockInsights,
    }
  }

  const response = await api.get(`/api/research/insights`, {
    params: { document_set_id: documentSetId },
  })
  return response.data
}

/**
 * Empirical decision support analysis
 * @param {object} decisionRequest
 * @returns {Promise<object>}
 */
export async function analyzeDecision(decisionRequest) {
  if (USE_MOCK) {
    await delay(500)
    return {
      decision_question: decisionRequest.research_question,
      options: decisionRequest.candidate_approaches?.map((a) => ({ name: a, trade_offs: 'Empirically evaluated.' })) || [],
      recommendation: decisionRequest.candidate_approaches?.[0] || 'Selected Option',
      evidence: ['Empirical benchmarks indicate performance advantages.'],
      confidence: 0.9,
      uncertainty: 'Subject to runtime hardware constraints.',
    }
  }

  const response = await api.post('/api/decision/analyze', decisionRequest)
  return response.data
}

export default {
  getGraph,
  queryKnowledge,
  getInsights,
  analyzeDecision,
}

