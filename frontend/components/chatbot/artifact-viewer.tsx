'use client'

import { memo, useMemo, useState } from 'react'
import { X, Copy, Download, Maximize2, Minimize2 } from 'lucide-react'
import { motion } from 'framer-motion'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { ScrollArea } from '@/components/ui/scroll-area'
import { cn, copyToClipboard } from '@/lib/utils'
import { CodeArtifact } from './code-artifact'
import { TextArtifact } from './text-artifact'
import { SheetArtifact } from './sheet-artifact'
import { SheetClarifications } from './sheet-clarifications'
import { DocumentArtifact } from './document-artifact'
import { ArtifactMetadataPanel } from './artifact-metadata-panel'
import type { Artifact } from '@/types'
import { toast } from 'sonner'

export interface ArtifactViewerProps {
  artifact: Artifact
  onClose: () => void
}

/** Memoised: the chat beside the viewer draws again on every chunk of a reply, and the artifact stays the same. */
const ArtifactContent = memo(function ArtifactContent({ artifact }: { artifact: Artifact }) {
  return (
    <>
      {artifact.kind === 'code' && (
        <CodeArtifact
          content={artifact.content}
          language={artifact.language || 'javascript'}
          metadata={artifact.metadata}
        />
      )}
      {artifact.kind === 'text' && (
        <TextArtifact
          content={artifact.content}
          metadata={artifact.metadata}
        />
      )}
      {artifact.kind === 'sheet' && <SheetClarifications metadata={artifact.metadata} />}
      {artifact.kind === 'sheet' && (
        <SheetArtifact
          content={artifact.content}
          metadata={artifact.metadata}
        />
      )}
      {artifact.kind === 'image' && (
        <img src={artifact.content} alt={artifact.title} className="max-w-full h-auto" />
      )}
      {artifact.kind === 'document' && <DocumentArtifact artifact={artifact} />}
    </>
  )
})

export function ArtifactViewer({ artifact, onClose }: ArtifactViewerProps) {
  const [isFullscreen, setIsFullscreen] = useState(false)

  const cleanedMetadata = useMemo(() => {
    if (!artifact.metadata) return {}
    return Object.fromEntries(
      Object.entries(artifact.metadata).filter(([_, value]) => value !== undefined && value !== null && value !== '')
    )
  }, [artifact.metadata])

  const handleCopy = async () => {
    if (await copyToClipboard(artifact.content)) {
      toast.success('Copied to clipboard')
    }
  }

  const handleDownload = () => {
    const blob = new Blob([artifact.content], { type: 'text/plain' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${artifact.title}.${artifact.kind === 'code' ? artifact.language || 'txt' : 'txt'}`
    a.click()
    URL.revokeObjectURL(url)
    toast.success('Downloaded')
  }

  return (
    <div className={cn('flex h-full w-full flex-col', isFullscreen && 'fixed inset-0 z-[100] bg-background')}>
      {/* Header */}
      <div className="flex items-center justify-between border-b border-border px-6 py-4 bg-muted">
        <div className="flex-1 min-w-0">
          <h3 className="text-lg font-semibold text-foreground truncate">{artifact.title}</h3>
          <div className="flex items-center space-x-2 mt-1">
            <Badge variant="outline" className="bg-agent/10 border-agent/20 text-agent text-xs">
              {artifact.kind}
            </Badge>
            {artifact.language && (
              <Badge variant="outline" className="bg-info/10 border-info/20 text-info text-xs">
                {artifact.language}
              </Badge>
            )}
          </div>
        </div>
        
        <div className="flex items-center space-x-2 ml-4">
          <Button aria-label="Copy artifact"
            variant="ghost"
            size="sm"
            onClick={handleCopy}
            className="text-muted-foreground hover:text-foreground"
          >
            <Copy className="w-4 h-4" aria-hidden="true" />
          </Button>
          <Button aria-label="Download artifact"
            variant="ghost"
            size="sm"
            onClick={handleDownload}
            className="text-muted-foreground hover:text-foreground"
          >
            <Download className="w-4 h-4" aria-hidden="true" />
          </Button>
          <Button aria-label={isFullscreen ? 'Exit fullscreen' : 'Enter fullscreen'}
            variant="ghost"
            size="sm"
            onClick={() => setIsFullscreen(!isFullscreen)}
            className="text-muted-foreground hover:text-foreground"
          >
            {isFullscreen ? (
              <Minimize2 className="w-4 h-4" aria-hidden="true" />
            ) : (
              <Maximize2 className="w-4 h-4" aria-hidden="true" />
            )}
          </Button>
          <Button aria-label="Close artifact viewer"
            variant="ghost"
            size="sm"
            onClick={onClose}
            className="text-muted-foreground hover:text-foreground"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </Button>
        </div>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-scroll">
        <div className="px-6 py-8">
          <ArtifactContent artifact={artifact} />
        </div>
      </div>

      {/* Metadata */}
      <ArtifactMetadataPanel metadata={cleanedMetadata} />
    </div>
  )
}

