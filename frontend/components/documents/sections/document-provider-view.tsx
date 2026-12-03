'use client'

import { useSelectRootFolder, useTriggerSync } from '@/hooks/use-cloud-storage'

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

interface DocumentProviderViewProps {
  readonly provider: OpenedProvider
  readonly documents: BackendDocument[]
  readonly actions: DocumentActions
  readonly onBack: () => void
  readonly onProviderChange: (provider: OpenedProvider) => void
  readonly onOpenUpload: () => void
}

/**
 * The browser of one storage provider, in place of the Documents tabs: Automatos storage lists the documents, a
 * cloud app its folders. Moved from document-management.tsx.
 */
export function DocumentProviderView({
  provider,
  documents,
  actions,
  onBack,
  onProviderChange,
  onOpenUpload,
}: DocumentProviderViewProps) {
  const triggerSyncMutation = useTriggerSync()
  const selectRootFolderMutation = useSelectRootFolder()

  if (LOCAL_TYPES.has(provider.type)) {
    return (
      <LocalStorageBrowser
        documents={documents}
        onBack={onBack}
        onUpload={onOpenUpload}
        onViewDetails={actions.openListedDetails}
        onDownload={downloadDocument}
        onDelete={actions.askDelete}
      />
    )
  }

  // A cloud provider's card always carries its connection.
  const connectionId = provider.connectionId as number
  return (
    <ProviderBrowser
      providerName={provider.name}
      providerType={provider.type}
      connectionId={connectionId}
      rootFolder={provider.rootFolder}
      onBack={onBack}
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
