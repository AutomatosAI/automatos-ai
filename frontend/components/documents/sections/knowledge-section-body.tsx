'use client'

import type { ReactNode } from 'react'

import type { KbSection } from '@/lib/documents/sections'

import { CodeGraphSection } from './codegraph-section'
import { DatabaseSection } from './database-section'
import { DocumentsSection } from './documents-section'
import { KnowledgeGraphSection } from './knowledge-graph-section'
import { MemorySection } from './memory-section'
import type { BackendDocument } from './types'

interface KnowledgeSectionBodyProps {
  /** The section the address names. */
  readonly section: KbSection
  /** Whether the dialog the head's button opens is open, for the sections that draw it themselves. */
  readonly adding: boolean
  readonly onAddingChange: (open: boolean) => void
  /** What the Documents section needs from the page: its documents and Studio's team filter. */
  readonly documents: BackendDocument[]
  /** The page's team filter, or null for all teams. */
  readonly team: string | null
  readonly isLoading?: boolean
  readonly isError?: boolean
  readonly error?: unknown
  readonly teamFilterBar: ReactNode
  readonly canEdit: boolean
  /** Reads the documents again (the page's one read); the Processing tab's buttons call it. */
  readonly onRefreshDocuments?: () => Promise<unknown>
}

/** PRD-291 §4.10 — the one section on screen; the others are not mounted. */
export function KnowledgeSectionBody(props: KnowledgeSectionBodyProps) {
  const { section, adding, onAddingChange, documents, team, isLoading, isError, error, teamFilterBar, canEdit, onRefreshDocuments } = props
  switch (section) {
    case 'database':
      return <DatabaseSection adding={adding} onAddingChange={onAddingChange} />
    case 'codegraph':
      return <CodeGraphSection adding={adding} onAddingChange={onAddingChange} />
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
          onOpenUpload={() => onAddingChange(true)}
          canEdit={canEdit}
          onRefreshDocuments={onRefreshDocuments}
        />
      )
  }
}
