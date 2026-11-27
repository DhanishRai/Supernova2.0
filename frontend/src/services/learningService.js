import { api, USE_MOCK, delay } from './api'
import mockLearning from '@/mocks/mockLearning'
import mockQuiz from '@/mocks/mockQuiz'

/**
 * Fetch structured learning path generated from internalized knowledge
 * @param {string} [documentSetId='default-set']
 * @returns {Promise<{ modules: Array, recommendedOrder: Array }>}
 */
export async function getLearningPath(documentSetId = 'default-set') {
  if (USE_MOCK) {
    await delay(350)
    return {
      modules: [],
      recommendedOrder: [],
      documentSetId,
      ...mockLearning,
    }
  }

  const response = await api.get(`/api/learning/path`, {
    params: { document_set_id: documentSetId },
  })
  return response.data
}

/**
 * Fetch quiz questions for recall and understanding
 * @param {string} [documentSetId='default-set']
 * @returns {Promise<{ questions: Array }>}
 */
export async function getQuiz(documentSetId = 'default-set') {
  if (USE_MOCK) {
    await delay(350)
    return {
      questions: [],
      documentSetId,
      ...mockQuiz,
    }
  }

  const response = await api.get(`/api/learning/quiz`, {
    params: { document_set_id: documentSetId },
  })
  return response.data
}

export default {
  getLearningPath,
  getQuiz,
}

