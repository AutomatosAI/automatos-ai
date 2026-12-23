'use client'

import { useRef } from 'react'
import { Network, Upload } from 'lucide-react'

import { Button } from '@/components/ui/button'

import { useGraphImport } from './use-graph-import'

interface KnowledgeHeadActionsProps {
  /** Whether an upload is in flight. */
  readonly uploading: boolean
  /** Opens the upload dialog. */
  readonly onUpload: () => void
}

/** The Knowledge Base head's two buttons, Import Graph and Upload Documents. Moved from document-management.tsx. */
export function KnowledgeHeadActions({ uploading, onUpload }: KnowledgeHeadActionsProps) {
  const graphFileRef = useRef<HTMLInputElement>(null)
  const { importing, importGraph } = useGraphImport(graphFileRef)

  return (
    <div className="flex items-center gap-2">
      <input ref={graphFileRef} type="file" accept=".json" onChange={importGraph} className="hidden" />
      <Button
        variant="outline"
        onClick={() => graphFileRef.current?.click()}
        disabled={importing}
      >
        <Network className={`w-4 h-4 mr-2 ${importing ? 'animate-spin' : ''}`} />
        {importing ? 'Importing...' : 'Import Graph'}
      </Button>
      <Button
        variant="outline"
        onClick={onUpload}
        disabled={uploading}
      >
        <Upload className={`w-4 h-4 mr-2 ${uploading ? 'animate-spin' : ''}`} />
        {uploading ? 'Uploading...' : 'Upload Documents'}
      </Button>
    </div>
  )
}
