'use client'

import { useState } from 'react'

import { useSelectRootFolder, useTriggerSync } from '@/hooks/use-cloud-storage'

import { ProviderBrowser } from '../provider-browser'

import { driveBrand, driveState, type DriveConnection } from './storage-sources'

/** One connected drive: how it stands, and its folders and files, to choose what is synced and to sync it. */
export function DriveDocuments({ drive }: { readonly drive: DriveConnection }) {
  const triggerSync = useTriggerSync()
  const selectRootFolder = useSelectRootFolder()
  // The folder chosen here, until the drive is read again with it.
  const [chosenFolder, setChosenFolder] = useState<string | null>(null)
  const rootFolder = chosenFolder ?? drive.root_folder_path ?? undefined

  return (
    <ProviderBrowser
      providerName={driveBrand(drive.app_name).name}
      state={driveState(drive, rootFolder)}
      connectionId={drive.id}
      rootFolder={rootFolder}
      onSync={async () => {
        // A sync that failed is answered like any other: its status says so.
        const job = await triggerSync.mutateAsync(drive.id)
        if (job.status === 'failed') throw new Error(job.message)
      }}
      onSelectRootFolder={async (path) => {
        await selectRootFolder.mutateAsync({ connectionId: drive.id, rootFolderPath: path })
        setChosenFolder(path)
      }}
    />
  )
}
