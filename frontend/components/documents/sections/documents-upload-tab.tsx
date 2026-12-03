'use client'

import { useState, type DragEvent } from 'react'
import { Plus, Upload } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'

interface DocumentsUploadTabProps {
  /** Whether an upload is in flight. */
  readonly uploading: boolean
  /** Uploads files dropped on the area. */
  readonly onDropFiles: (files: FileList) => void
  /** Opens the upload dialog. */
  readonly onOpenUpload: () => void
  /** False for a viewer: Choose Files is disabled (the page reads it from the workspace). */
  readonly canEdit: boolean
}

/** The Upload tab: a drop area and Choose Files. Moved from document-management.tsx. */
export function DocumentsUploadTab({ uploading, onDropFiles, onOpenUpload, canEdit }: DocumentsUploadTabProps) {
  const [dragActive, setDragActive] = useState(false)

  const handleDrag = (e: DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true)
    } else if (e.type === 'dragleave') {
      setDragActive(false)
    }
  }

  const handleDrop = (e: DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      onDropFiles(e.dataTransfer.files)
    }
  }

  return (
    <Card className="glass-card">
      <CardHeader>
        <CardTitle>Upload Documents</CardTitle>
      </CardHeader>
      <CardContent>
        <div
          className={`border-2 border-dashed rounded-lg p-8 text-center transition-all duration-220 ${
            dragActive
              ? 'border-primary bg-primary/5'
              : 'border-border/50 hover:border-primary/50'
          }`}
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
        >
          <Upload className={`w-12 h-12 mx-auto mb-4 ${
            dragActive ? 'text-primary' : 'text-muted-foreground'
          } ${uploading ? 'animate-bounce' : ''}`} />

          {uploading ? (
            <div className="space-y-4">
              <h3 className="text-lg font-semibold">Uploading...</h3>
              <div className="w-full bg-secondary rounded-full h-2">
                <div
                  className="bg-gradient-to-r from-warning to-destructive h-2 rounded-full transition-all duration-300 animate-pulse"
                />
              </div>
              <p className="text-sm text-muted-foreground">Processing files...</p>
            </div>
          ) : (
            <>
              <h3 className="text-lg font-semibold mb-2">
                {dragActive ? 'Drop files here' : 'Drag and drop files here'}
              </h3>
              <p className="text-muted-foreground mb-4">
                Supports PDF, DOCX, TXT, MD, XLSX, CSV, JSON, XML and more
              </p>
              <Button
                className="gradient-accent hover:opacity-90"
                onClick={onOpenUpload}
                disabled={uploading || !canEdit}
                title={canEdit ? undefined : 'Viewers have read-only access'}
              >
                <Plus className="w-4 h-4 mr-2" />
                Choose Files
              </Button>
            </>
          )}
        </div>
      </CardContent>
    </Card>
  )
}
