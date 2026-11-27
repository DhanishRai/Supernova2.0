import { api, USE_MOCK, delay } from './api'
import mockDocuments from '@/mocks/mockDocuments'

// In-memory store for tracking simulated mock processing progress
const mockJobStore = new Map()

/**
 * Upload a research paper document (PDF)
 * @param {File} file
 * @param {(progress: number) => void} [onProgress]
 * @returns {Promise<{ document_id: string, filename: string }>}
 */
export async function uploadDocument(file, onProgress) {
  if (USE_MOCK) {
    // Simulate upload progress
    const steps = [15, 35, 60, 85, 100]
    for (const step of steps) {
      await delay(120)
      if (typeof onProgress === 'function') {
        onProgress(step)
      }
    }

    const docId = `doc-${Date.now()}-${Math.random().toString(36).substring(2, 7)}`

    // Seed mock processing tracking
    mockJobStore.set(docId, {
      startTime: Date.now(),
      filename: file.name,
      fileSize: file.size,
      shouldFail: file.name.toLowerCase().includes('fail') || file.name.toLowerCase().includes('corrupt'),
    })

    return {
      document_id: docId,
      filename: file.name,
    }
  }

  const formData = new FormData()
  formData.append('file', file)

  const response = await api.post('/api/documents/upload', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
    onUploadProgress: (progressEvent) => {
      if (progressEvent.total && typeof onProgress === 'function') {
        const percent = Math.round((progressEvent.loaded * 100) / progressEvent.total)
        onProgress(percent)
      }
    },
  })

  const firstDoc = response.data?.documents?.[0]
  return {
    ...response.data,
    document_id: response.data?.document_id || firstDoc?.document_id,
    filename: response.data?.filename || firstDoc?.filename || file.name,
  }
}

/**
 * Get processing status of an uploaded document
 * @param {string} documentId
 * @returns {Promise<{ document_id: string, status: 'queued'|'processing'|'completed'|'failed', progress: number, stage?: string, error?: string }>}
 */
export async function getDocumentStatus(documentId) {
  if (USE_MOCK) {
    await delay(150)
    const job = mockJobStore.get(documentId) || {
      startTime: Date.now() - 10000,
      filename: 'document.pdf',
      shouldFail: false,
    }

    const elapsed = Date.now() - job.startTime

    // Deliberate simulated failure for testing failure states
    if (job.shouldFail && elapsed > 3000) {
      return {
        document_id: documentId,
        status: 'failed',
        progress: 42,
        stage: 'Chunking',
        error: 'PDF parsing failed: Encrypted or corrupted file structure.',
      }
    }

    // ~8 second lifecycle
    if (elapsed < 1200) {
      return {
        document_id: documentId,
        status: 'queued',
        progress: 5,
        stage: 'Queued for processing',
      }
    } else if (elapsed < 3000) {
      const stageProgress = Math.min(30, Math.round(5 + ((elapsed - 1200) / 1800) * 25))
      return {
        document_id: documentId,
        status: 'processing',
        progress: stageProgress,
        stage: 'Parsing PDF',
      }
    } else if (elapsed < 5000) {
      const stageProgress = Math.min(55, Math.round(30 + ((elapsed - 3000) / 2000) * 25))
      return {
        document_id: documentId,
        status: 'processing',
        progress: stageProgress,
        stage: 'Chunking',
      }
    } else if (elapsed < 7000) {
      const stageProgress = Math.min(80, Math.round(55 + ((elapsed - 5000) / 2000) * 25))
      return {
        document_id: documentId,
        status: 'processing',
        progress: stageProgress,
        stage: 'Extracting findings',
      }
    } else if (elapsed < 8500) {
      const stageProgress = Math.min(98, Math.round(80 + ((elapsed - 7000) / 1500) * 18))
      return {
        document_id: documentId,
        status: 'processing',
        progress: stageProgress,
        stage: 'Building graph',
      }
    } else {
      return {
        document_id: documentId,
        status: 'completed',
        progress: 100,
        stage: 'Processing completed',
      }
    }
  }

  const response = await api.get(`/api/documents/status/${documentId}`)
  return response.data
}

/**
 * Initiate background processing for uploaded documents
 * @param {string[]} documentIds
 * @returns {Promise<{ queued_count: number, items: Array }>}
 */
export async function processDocuments(documentIds) {
  if (USE_MOCK) {
    return { queued_count: documentIds.length, items: [] }
  }

  const response = await api.post('/api/documents/process', {
    document_ids: documentIds,
  })
  return response.data
}

/**
 * List all uploaded documents from MongoDB
 * @param {number} [limit=50]
 * @returns {Promise<{ documents: Array, total: number }>}
 */
export async function listDocuments(limit = 50) {
  if (USE_MOCK) {
    return { documents: mockDocuments, total: mockDocuments.length }
  }

  const response = await api.get('/api/documents', {
    params: { limit },
  })
  return response.data
}

/**
 * Retry processing for a document
 * @param {string} documentId
 * @param {string} filename
 */
export function resetMockDocument(documentId, filename = 'retry.pdf') {
  if (USE_MOCK) {
    mockJobStore.set(documentId, {
      startTime: Date.now(),
      filename,
      shouldFail: false,
    })
  }
}

export default {
  uploadDocument,
  getDocumentStatus,
  processDocuments,
  listDocuments,
  resetMockDocument,
}

