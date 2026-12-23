'use client'

import type { ReactNode } from 'react'

import type { KbSection } from '@/lib/documents/sections'

import { CodeGraphSection } from './codegraph-section'
import { DatabaseSection } from './database-section'
import { DocumentsSection } from './documents-section'
import { KnowledgeGraphSection } from './knowledge-graph-section'
import { MemorySection } from './memory-section'
import type { BackendDocument } from './types'
import type { DocumentUpload } from './use-document-upload'

interface KnowledgeSectionBodyProps {
  /** The section the address names. */
  readonly section: KbSection
  /** What the Documents section needs from the page: its documents, Studio's team filter and the page's upload. */
  readonly documents: BackendDocument[]
  /** The page's team filter, or null for all teams. */
  readonly team: string | null
  readonly isLoading?: boolean
  readonly isError?: boolean
  readonly error?: unknown
  readonly teamFilterBar: ReactNode
  readonly upload: DocumentUpload
  readonly onOpenUpload: () => void
  readonly canEdit: boolean
  /** Reads the documents again (the page's one read); the Processing tab's buttons call it. */
  readonly onRefreshDocuments?: () => Promise<unknown>
}

/** PRD-291 §4.10 — the one section on screen; the others are not mounted. */
export function KnowledgeSectionBody(props: KnowledgeSectionBodyProps) {
  const { section, documents, team, isLoading, isError, error, teamFilterBar, upload, onOpenUpload, canEdit, onRefreshDocuments } = props
  switch (section) {
    case 'database':
      return <DatabaseSection />
    case 'codegraph':
      return <CodeGraphSection />
    case 'knowledge-graph':
      return <KnowledgeGraphSection />
    case 'memory':
      return <MemorySection />
    case 'documents':
      return (
        <DocumentsSection
          documents={documents}
          team={team}
          isLoading={isLoading}
          isError={isError}
          error={error}
          teamFilterBar={teamFilterBar}
          upload={upload}
          onOpenUpload={onOpenUpload}
          canEdit={canEdit}
          onRefreshDocuments={onRefreshDocuments}
        />
      )
  }
}
