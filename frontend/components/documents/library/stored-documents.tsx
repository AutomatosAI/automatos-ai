'use client'

import { ErrorState } from '@/components/shared'
import { useDocumentPages, useDocumentTotals } from '@/hooks/use-document-lists'

import { LoadingRows } from '../processing/listed-documents'
import { downloadDocument } from '../sections/download-document'
import type { BackendDocument } from '../sections/types'
import type { DocumentActions } from '../sections/use-document-actions'

import { DocumentList } from './document-list'
import { DOCUMENTS_UNREAD, EMPTY_LIBRARY, EMPTY_LIBRARY_HINT, EMPTY_STORAGE, EMPTY_STORAGE_HINT, EMPTY_TEAM_LIBRARY } from './library-copy'

/** The page `useDocuments` loads, the server's own size: the list goes on from there. */
const LIST_PAGE = 100

interface StoredDocumentsProps {
  /** Every document, or only those kept in Automatos storage (none a drive's sync brought). */
  readonly scope: 'all' | 'automatos'
  /** The documents the page has loaded: the first page of the list of every document. */
  readonly documents: readonly BackendDocument[]
  /** The page's team filter, or null for all teams. */
  readonly team: string | null
  readonly actions: DocumentActions
  readonly onOpenUpload: () => void
  readonly canEdit: boolean
}

function emptyWords(scope: StoredDocumentsProps['scope'], team: string | null) {
  if (scope === 'automatos') return { title: EMPTY_STORAGE, hint: EMPTY_STORAGE_HINT }
  return { title: team === null ? EMPTY_LIBRARY : EMPTY_TEAM_LIBRARY, hint: EMPTY_LIBRARY_HINT }
}

/** The documents the knowledge base holds: the loaded ones, with the rest a page at a time (PRD-315 3.3, 4.11). */
export function StoredDocuments({ scope, documents, team, actions, onOpenUpload, canEdit }: StoredDocumentsProps) {
  const everything = scope === 'all'
  const synced = everything ? undefined : false
  const { data: totals } = useDocumentTotals(team, synced)
  const pages = useDocumentPages({ team, synced, pageSize: LIST_PAGE, total: totals?.total, firstPage: everything ? documents : undefined })

  if (pages.loading) return <LoadingRows />
  if (pages.error) return <ErrorState title={DOCUMENTS_UNREAD} error={pages.error} onRetry={pages.retry} />
  return (
    <DocumentList
      documents={pages.documents}
      total={totals?.total}
      hasMore={pages.hasMore}
      loadingMore={pages.loadingMore}
      onShowMore={() => void pages.showMore()}
      empty={emptyWords(scope, team)}
      onUpload={onOpenUpload}
      canEdit={canEdit}
      onViewDetails={actions.showDetails}
      onDownload={(id, filename) => void downloadDocument(id, filename)}
      onDelete={actions.askDelete}
    />
  )
}
