'use client'

import { useCloudConnections } from '@/hooks/use-cloud-storage'

import { DriveDocuments } from '../library/drive-documents'
import { StorageFilter } from '../library/storage-filter'
import { ALL_STORAGE, AUTOMATOS_STORAGE, driveStorage, type DriveConnection, type StorageChoice } from '../library/storage-sources'
import { StoredDocuments } from '../library/stored-documents'

import type { BackendDocument } from './types'
import type { DocumentActions } from './use-document-actions'

/** One list for every render, so the filter is not built again while the drives are read. */
const NO_DRIVES: DriveConnection[] = []

interface DocumentsLibraryTabProps {
  /** The first page of the documents under the page's team filter. */
  readonly documents: readonly BackendDocument[]
  /** The page's team filter, or null for all teams. */
  readonly team: string | null
  /** What the filter shows, kept by the section so it holds while the person looks at another of its tabs. */
  readonly storage: StorageChoice
  readonly onStorageChange: (storage: StorageChoice) => void
  readonly actions: DocumentActions
  readonly onOpenUpload: () => void
  readonly canEdit: boolean
}

/**
 * PRD-315 4.11: the Library opens on the newest documents, whatever storage they came from, with the storage as a
 * filter over them. A drive shows its own folders in place of the list; one that is no longer connected gives way to
 * every document.
 */
export function DocumentsLibraryTab({ documents, team, storage, onStorageChange, actions, onOpenUpload, canEdit }: DocumentsLibraryTabProps) {
  const { data: drives = NO_DRIVES, isLoading, error, refetch } = useCloudConnections()
  const drive = drives.find((one) => driveStorage(one) === storage)
  const automatosOnly = storage === AUTOMATOS_STORAGE
  const scope = automatosOnly ? 'automatos' : 'all'

  return (
    <>
      <StorageFilter
        storage={drive || automatosOnly ? storage : ALL_STORAGE}
        drives={drives}
        reading={isLoading}
        error={error}
        onRetry={() => void refetch()}
        onChange={onStorageChange}
      />
      {drive ? (
        <DriveDocuments key={drive.id} drive={drive} />
      ) : (
        <StoredDocuments key={scope} scope={scope} documents={documents} team={team} actions={actions} onOpenUpload={onOpenUpload} canEdit={canEdit} />
      )}
    </>
  )
}
