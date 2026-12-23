'use client'

import { useSelectRootFolder, useTriggerSync } from '@/hooks/use-cloud-storage'
import { useDocumentPages, useDocumentTotals } from '@/hooks/use-document-lists'

import { LocalStorageBrowser } from '../local-storage-browser'
import { ProviderBrowser } from '../provider-browser'

import { downloadDocument } from './download-document'
import type { BackendDocument } from './types'
import type { DocumentActions } from './use-document-actions'

/** A storage provider opened from the Library's provider cards. */
export interface OpenedProvider {
  readonly name: string
  readonly type: string
  readonly connectionId?: number
  readonly rootFolder?: string
}

const LOCAL_TYPES = new Set(['manual', 'manual-old'])

/** The page `useDocuments` loads, the server's own size: the browser goes on from there. */
const LIST_PAGE = 100

interface LocalStorageProps {
  /** The documents the page has loaded: the first page of the list. */
  readonly documents: BackendDocument[]
  /** The page's team filter, or null for all teams. */
  readonly team: string | null
  readonly actions: DocumentActions
  readonly onBack: () => void
  readonly onOpenUpload: () => void
}

interface DocumentProviderViewProps extends LocalStorageProps {
  readonly provider: OpenedProvider
  readonly onProviderChange: (provider: OpenedProvider) => void
}

/** Automatos storage: the loaded documents, with the rest a page at a time (PRD-315 3.3). */
function LocalStorage({ documents, team, actions, onBack, onOpenUpload }: LocalStorageProps) {
  const { data: totals } = useDocumentTotals(team)
  const pages = useDocumentPages({ team, pageSize: LIST_PAGE, total: totals?.total, firstPage: documents })
  return (
    <LocalStorageBrowser
      documents={pages.documents}
      total={totals?.total}
      hasMore={pages.hasMore}
      loadingMore={pages.loadingMore}
      onShowMore={() => void pages.showMore()}
      onBack={onBack}
      onUpload={onOpenUpload}
      onViewDetails={actions.showDetails}
      onDownload={downloadDocument}
      onDelete={actions.askDelete}
    />
  )
}

/**
 * The browser of one storage provider, in place of the Documents tabs: Automatos storage lists the documents, a
 * cloud app its folders. Moved from document-management.tsx.
 */
export function DocumentProviderView({
  provider,
  onProviderChange,
  ...local
}: DocumentProviderViewProps) {
  const triggerSyncMutation = useTriggerSync()
  const selectRootFolderMutation = useSelectRootFolder()

  if (LOCAL_TYPES.has(provider.type)) return <LocalStorage {...local} />

  // A cloud provider's card always carries its connection.
  const connectionId = provider.connectionId as number
  return (
    <ProviderBrowser
      providerName={provider.name}
      providerType={provider.type}
      connectionId={connectionId}
      rootFolder={provider.rootFolder}
      onBack={local.onBack}
      onSync={async () => {
        await triggerSyncMutation.mutateAsync(connectionId)
      }}
      onSelectRootFolder={async (path) => {
        await selectRootFolderMutation.mutateAsync({ connectionId, rootFolderPath: path })
        onProviderChange({ ...provider, rootFolder: path })
      }}
    />
  )
}
