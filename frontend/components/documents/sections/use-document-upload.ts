'use client'

import { useUploadDocument } from '@/hooks/use-document-api'

export interface DocumentUpload {
  /** Whether an upload is in flight (the head's button shows it). */
  readonly uploading: boolean
  /** Uploads the files one after another. Throws at the first that fails, so the dialog never says it is done. */
  readonly uploadFiles: (files: FileList, teamAccess?: readonly string[]) => Promise<void>
}

/** The Knowledge Base's uploads: one per page, so the head's button shows an upload the dialog started. */
export function useDocumentUpload(): DocumentUpload {
  const uploadDocumentMutation = useUploadDocument()

  const uploadFiles = async (files: FileList, teamAccess: readonly string[] = []) => {
    for (const file of Array.from(files)) {
      // The mutation hook shows the person a failure; it is thrown on to the dialog.
      await uploadDocumentMutation.mutateAsync({ file, metadata: { description: '', tags: [], team_access: [...teamAccess] } })
    }
  }

  return { uploading: uploadDocumentMutation.isLoading, uploadFiles }
}
