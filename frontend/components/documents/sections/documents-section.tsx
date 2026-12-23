'use client'

import { useState, type ReactNode } from 'react'

import { ErrorState, LoadingState } from '@/components/shared'
import { useWorkspace } from '@/components/workspace-provider'
import type { SearchResult } from '@/hooks/use-semantic-search-api'

import { DocumentDialogs } from './document-dialogs'
import { DocumentProviderView, type OpenedProvider } from './document-provider-view'
import { DEFAULT_DOCUMENT_TAB, DOCUMENT_TAB_IDS, DocumentTabs } from './document-tabs'
import type { BackendDocument } from './types'
import type { DocumentUpload } from './use-document-upload'
import { useDocumentActions } from './use-document-actions'
import { keptOneOf, useKeptChoice } from './use-kept-choice'

interface DocumentsSectionProps {
  /** The first page of the documents under the page's team filter. */
  readonly documents: BackendDocument[]
  /** The page's team filter, or null for all teams. */
  readonly team: string | null
  readonly isLoading?: boolean
  readonly isError?: boolean
  readonly error?: unknown
  /** Studio's team filter, drawn at the top of this section; null where Classic draws it above the sections. */
  readonly teamFilterBar: ReactNode
  readonly upload: DocumentUpload
  readonly onOpenUpload: () => void
  /** False for a viewer (workspace-provider's read-only flag). */
  readonly canEdit: boolean
  /** Reads the documents again (the page's one read), for the Processing tab. */
  readonly onRefreshDocuments?: () => Promise<unknown>
}

/**
 * PRD-291 §4.10 — the Documents section (`/documents`): a provider's browser, or the six tabs of its own. Its open
 * tab is kept across a move between sections, per workspace, for as long as the app is open (use-kept-choice.ts), as
 * it was while the page stayed mounted; a kept tab that is not one of the six opens Library. The provider opened and
 * the search result picked live here, so they hold while the person stays in the section and reset on a move.
 */
export function DocumentsSection({
  documents,
  team,
  isLoading,
  isError,
  error,
  teamFilterBar,
  upload,
  onOpenUpload,
  canEdit,
  onRefreshDocuments,
}: DocumentsSectionProps) {
  const [keptTab, setTab] = useKeptChoice('documents-tab', useWorkspace().workspace?.id)
  const tab = keptOneOf(keptTab, DOCUMENT_TAB_IDS, DEFAULT_DOCUMENT_TAB)
  const [provider, setProvider] = useState<OpenedProvider | null>(null)
  const [searchResult, setSearchResult] = useState<SearchResult | null>(null)
  const actions = useDocumentActions()

  const handleRetry = onRefreshDocuments ? () => void onRefreshDocuments() : undefined

  return (
    <div className="space-y-6">
      {/* Studio (PRD-244): the Documents section owns the team filter that scopes it. */}
      {teamFilterBar}
      {isLoading ? (
        <LoadingState variant="list" label="Loading documents…" />
      ) : isError ? (
        <ErrorState
          title="Unable to load documents"
          error={error}
          onRetry={handleRetry}
        />
      ) : provider !== null ? (
        <DocumentProviderView
          provider={provider}
          documents={documents}
          team={team}
          actions={actions}
          onBack={() => setProvider(null)}
          onProviderChange={setProvider}
          onOpenUpload={onOpenUpload}
        />
      ) : (
        <DocumentTabs
          tab={tab}
          onTabChange={setTab}
          team={team}
          actions={actions}
          searchResult={searchResult}
          onSearchResult={setSearchResult}
          onOpenProvider={setProvider}
          uploading={upload.uploading}
          onDropFiles={(files) => void upload.uploadFiles(files)}
          onOpenUpload={onOpenUpload}
          canEdit={canEdit}
          onRefreshDocuments={onRefreshDocuments}
        />
      )}
      <DocumentDialogs actions={actions} />
    </div>
  )
}
