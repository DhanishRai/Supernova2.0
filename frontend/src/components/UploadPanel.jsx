import React, { useState, useRef } from 'react'
import { useWorkspace } from '@/context/WorkspaceContext'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import { Alert, AlertTitle, AlertDescription } from '@/components/ui/alert'
import {
  Attachment,
  AttachmentMedia,
  AttachmentContent,
  AttachmentTitle,
  AttachmentDescription,
  AttachmentActions,
  AttachmentAction,
} from '@/components/ui/attachment'
import { UploadCloud, FileText, X, AlertCircle, FilePlus } from 'lucide-react'

function formatFileSize(bytes) {
  if (!bytes || bytes === 0) return '0 B'
  const kb = bytes / 1024
  if (kb < 1024) {
    return `${kb.toFixed(1)} KB`
  }
  const mb = kb / 1024
  return `${mb.toFixed(2)} MB`
}

export function UploadPanel() {
  const { documents, addFiles, removeDocument } = useWorkspace()
  const [isDragging, setIsDragging] = useState(false)
  const [rejectedFilesMessage, setRejectedFilesMessage] = useState(null)
  const fileInputRef = useRef(null)

  const handleDragOver = (e) => {
    e.preventDefault()
    e.stopPropagation()
    setIsDragging(true)
  }

  const handleDragLeave = (e) => {
    e.preventDefault()
    e.stopPropagation()
    setIsDragging(false)
  }

  const processFiles = (files) => {
    if (!files || files.length === 0) return

    const fileList = Array.from(files)
    const validPdfs = []
    const invalidFiles = []

    fileList.forEach((file) => {
      const isPdf =
        file.type === 'application/pdf' ||
        file.name.toLowerCase().endsWith('.pdf')

      if (isPdf) {
        validPdfs.push(file)
      } else {
        invalidFiles.push(file.name)
      }
    })

    if (invalidFiles.length > 0) {
      setRejectedFilesMessage(
        `Rejected ${invalidFiles.length} non-PDF file(s): ${invalidFiles.join(
          ', ',
        )}. Please upload PDF research papers only.`,
      )
    } else {
      setRejectedFilesMessage(null)
    }

    if (validPdfs.length > 0) {
      addFiles(validPdfs)
    }
  }

  const handleDrop = (e) => {
    e.preventDefault()
    e.stopPropagation()
    setIsDragging(false)

    if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
      processFiles(e.dataTransfer.files)
    }
  }

  const handleFileInputChange = (e) => {
    if (e.target?.files && e.target.files.length > 0) {
      processFiles(e.target.files)
      // Reset input value so same files can be selected again if needed
      e.target.value = ''
    }
  }

  return (
    <div className="space-y-4">
      {/* Drag & Drop Zone */}
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        role="region"
        aria-label="PDF upload dropzone"
        className={`flex flex-col items-center justify-center rounded-base border-2 p-8 text-center transition-colors ${
          isDragging
            ? 'border-main bg-main/15 border-dashed shadow-shadow'
            : 'border-border border-dashed bg-secondary-background hover:bg-background'
        }`}
      >
        <div className="flex size-14 items-center justify-center rounded-base border-2 border-border bg-background shadow-shadow mb-3">
          <UploadCloud className="size-7 text-foreground" />
        </div>

        <h3 className="font-heading text-base tracking-tight mb-1">
          Upload research papers
        </h3>
        <p className="text-sm font-base text-foreground mb-4 max-w-sm">
          Drag and drop academic PDF papers here, or browse files from your computer.
        </p>

        <input
          ref={fileInputRef}
          type="file"
          accept="application/pdf,.pdf"
          multiple
          className="hidden"
          onChange={handleFileInputChange}
          id="pdf-file-upload"
        />

        <Button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          className="cursor-pointer"
        >
          <FilePlus className="size-4 mr-1.5" />
          Choose PDF files
        </Button>
      </div>

      {/* Rejected files banner if any were rejected */}
      {rejectedFilesMessage && (
        <Alert variant="destructive">
          <AlertCircle className="size-4" />
          <AlertTitle>Non-PDF files rejected</AlertTitle>
          <AlertDescription>
            {rejectedFilesMessage}
            <button
              type="button"
              onClick={() => setRejectedFilesMessage(null)}
              className="ml-2 underline font-heading text-xs cursor-pointer"
            >
              Dismiss
            </button>
          </AlertDescription>
        </Alert>
      )}

      {/* Uploaded Files Queue */}
      {documents.length > 0 && (
        <div className="space-y-2">
          <h4 className="font-heading text-xs uppercase tracking-wider text-muted-foreground">
            Queued & Uploaded Files ({documents.length})
          </h4>

          <div className="grid gap-2">
            {documents.map((doc) => (
              <div
                key={doc.localId}
                className="rounded-base border-2 border-border bg-background p-3 shadow-sm"
              >
                <div className="flex items-center justify-between gap-3">
                  <div className="flex items-center gap-3 min-w-0">
                    <div className="flex size-9 shrink-0 items-center justify-center rounded-base border-2 border-border bg-secondary-background">
                      <FileText className="size-4" />
                    </div>
                    <div className="min-w-0 flex-1">
                      <p className="font-heading text-sm truncate leading-tight">
                        {doc.filename}
                      </p>
                      <p className="text-xs font-base text-muted-foreground mt-0.5">
                        {formatFileSize(doc.size)} • {doc.stage || doc.status}
                      </p>
                    </div>
                  </div>

                  <Button
                    type="button"
                    variant="neutral"
                    size="icon"
                    className="size-7 shrink-0 cursor-pointer"
                    onClick={() => removeDocument(doc.localId)}
                    aria-label={`Remove ${doc.filename}`}
                  >
                    <X className="size-3.5" />
                  </Button>
                </div>

                {doc.status === 'uploading' && (
                  <div className="mt-2.5 space-y-1">
                    <div className="flex justify-between text-xs font-base text-muted-foreground">
                      <span>Uploading to workspace</span>
                      <span>{doc.uploadProgress}%</span>
                    </div>
                    <Progress value={doc.uploadProgress} />
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

export default UploadPanel

