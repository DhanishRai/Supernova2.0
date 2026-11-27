import React, { createContext, useContext, useState, useRef, useEffect, useCallback } from 'react'
import { uploadDocument, getDocumentStatus, resetMockDocument } from '@/services/documentService'
import { errorMessage } from '@/services/api'
import { toast } from '@/components/ui/toast'

const WorkspaceContext = createContext(null)

export function WorkspaceProvider({ children }) {
  const [documentSetId, setDocumentSetId] = useState('default-set')
  const [documents, setDocuments] = useState([])
  const [activity, setActivity] = useState([
    {
      id: 'act-init',
      text: 'Workspace initialized. Ready for research paper ingestion.',
      timestamp: new Date().toISOString(),
    },
  ])

  // Ref to always access the latest documents in polling without stale closures
  const documentsRef = useRef(documents)
  useEffect(() => {
    documentsRef.current = documents
  }, [documents])

  const logActivity = useCallback((text) => {
    setActivity((prev) => [
      {
        id: `act-${Date.now()}-${Math.random().toString(36).substring(2, 6)}`,
        text,
        timestamp: new Date().toISOString(),
      },
      ...prev.slice(0, 9), // keep latest 10
    ])
  }, [])

  const updateDocument = useCallback((localId, updates) => {
    setDocuments((prev) =>
      prev.map((doc) => (doc.localId === localId ? { ...doc, ...updates } : doc)),
    )
  }, [])

  const handleUpload = useCallback(
    async (file, localId) => {
      try {
        const result = await uploadDocument(file, (percent) => {
          updateDocument(localId, {
            uploadProgress: percent,
            stage: percent < 100 ? `Uploading (${percent}%)...` : 'Processing upload...',
          })
        })

        updateDocument(localId, {
          document_id: result.document_id,
          uploadProgress: 100,
          status: 'queued',
          progress: 5,
          stage: 'Queued for processing',
          error: null,
        })

        logActivity(`Uploaded "${file.name}" successfully`)
      } catch (err) {
        const errorText = errorMessage(err, 'Failed to upload document')
        updateDocument(localId, {
          status: 'failed',
          error: errorText,
          stage: 'Upload failed',
        })

        logActivity(`Upload failed for "${file.name}": ${errorText}`)
        toast.add({
          title: 'Upload failed',
          description: errorText,
          type: 'error',
        })
      }
    },
    [updateDocument, logActivity],
  )

  const addFiles = useCallback(
    (fileList) => {
      if (!fileList || fileList.length === 0) return

      const files = Array.from(fileList)
      let rejectedCount = 0

      files.forEach((file) => {
        const isPdf =
          file.type === 'application/pdf' ||
          file.name.toLowerCase().endsWith('.pdf')

        if (!isPdf) {
          rejectedCount++
          toast.add({
            title: 'Invalid file format',
            description: `Only PDF files are accepted. "${file.name}" was rejected.`,
            type: 'error',
          })
          return
        }

        const localId = `local-${Date.now()}-${Math.random().toString(36).substring(2, 7)}`
        const newDoc = {
          localId,
          document_id: null,
          filename: file.name,
          size: file.size,
          uploadProgress: 0,
          status: 'uploading',
          progress: 0,
          stage: 'Starting upload...',
          error: null,
          file, // saved for retries if needed
        }

        setDocuments((prev) => [newDoc, ...prev])
        handleUpload(file, localId)
      })

      if (rejectedCount > 0 && files.length === rejectedCount) {
        logActivity(`Rejected ${rejectedCount} non-PDF file(s)`)
      }
    },
    [handleUpload, logActivity],
  )

  const removeDocument = useCallback(
    (localId) => {
      const doc = documentsRef.current.find((d) => d.localId === localId)
      setDocuments((prev) => prev.filter((d) => d.localId !== localId))
      if (doc) {
        logActivity(`Removed "${doc.filename}" from workspace`)
      }
    },
    [logActivity],
  )

  const retryDocument = useCallback(
    (localId) => {
      const doc = documentsRef.current.find((d) => d.localId === localId)
      if (!doc) return

      logActivity(`Retrying processing for "${doc.filename}"`)

      if (doc.file) {
        // Retry full upload and processing
        updateDocument(localId, {
          status: 'uploading',
          uploadProgress: 0,
          progress: 0,
          stage: 'Retrying upload...',
          error: null,
        })
        handleUpload(doc.file, localId)
      } else if (doc.document_id) {
        // Reset processing state
        resetMockDocument(doc.document_id, doc.filename)
        updateDocument(localId, {
          status: 'queued',
          progress: 5,
          stage: 'Queued for processing',
          error: null,
        })
      }
    },
    [handleUpload, updateDocument, logActivity],
  )

  // Polling loop for active (queued or processing) documents every 1.5 seconds
  useEffect(() => {
    let isCancelled = false

    const intervalId = setInterval(async () => {
      const activeDocs = documentsRef.current.filter(
        (doc) =>
          doc.document_id &&
          (doc.status === 'queued' || doc.status === 'processing'),
      )

      if (activeDocs.length === 0) return

      for (const doc of activeDocs) {
        if (isCancelled) break

        try {
          const statusRes = await getDocumentStatus(doc.document_id)
          if (isCancelled) break

          // Status changed to completed
          if (statusRes.status === 'completed' && doc.status !== 'completed') {
            updateDocument(doc.localId, {
              status: 'completed',
              progress: 100,
              stage: statusRes.stage || 'Completed',
              error: null,
            })
            logActivity(`Completed processing "${doc.filename}"`)
            toast.add({
              title: 'Processing completed',
              description: `"${doc.filename}" is fully parsed and indexed.`,
              type: 'success',
            })
          }
          // Status changed to failed
          else if (statusRes.status === 'failed' && doc.status !== 'failed') {
            const errorMsg = statusRes.error || 'Document processing failed.'
            updateDocument(doc.localId, {
              status: 'failed',
              stage: statusRes.stage || 'Failed',
              error: errorMsg,
            })
            logActivity(`Processing failed for "${doc.filename}": ${errorMsg}`)
            toast.add({
              title: 'Processing error',
              description: errorMsg,
              type: 'error',
            })
          }
          // Normal progress update
          else {
            updateDocument(doc.localId, {
              status: statusRes.status,
              progress: statusRes.progress ?? doc.progress,
              stage: statusRes.stage ?? doc.stage,
            })
          }
        } catch (err) {
          // If server polling fails, update state or silently log to prevent crashing
          console.error(`Status polling failed for ${doc.filename}:`, err)
        }
      }
    }, 1500)

    return () => {
      isCancelled = true
      clearInterval(intervalId)
    }
  }, [updateDocument, logActivity])

  const value = {
    documentSetId,
    setDocumentSetId,
    documents,
    activity,
    addFiles,
    removeDocument,
    retryDocument,
    logActivity,
  }

  return (
    <WorkspaceContext.Provider value={value}>
      {children}
    </WorkspaceContext.Provider>
  )
}

export function useWorkspace() {
  const context = useContext(WorkspaceContext)
  if (!context) {
    throw new Error('useWorkspace must be used within a WorkspaceProvider')
  }
  return context
}

export default WorkspaceContext

