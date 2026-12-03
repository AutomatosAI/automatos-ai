'use client'

import { useRef, type ChangeEvent, type RefObject } from 'react'

import { useUploadDocument } from '@/hooks/use-document-api'

export interface DocumentUpload {
  /** The page's hidden file input, cleared after an upload. */
  readonly fileInputRef: RefObject<HTMLInputElement>
  /** Whether an upload is in flight (the head's button and the Upload tab show it). */
  readonly uploading: boolean
  readonly uploadFiles: (files: FileList | null, teamAccess?: string[]) => Promise<void>
  readonly uploadFromProvider: (files: FileList, providerId: string, connectionId?: number, teamAccess?: string[]) => Promise<void>
  readonly onFileInputChange: (event: ChangeEvent<HTMLInputElement>) => void
}

/**
 * The Knowledge Base's uploads, one per page so the head's Upload Documents button shows an upload started from the
 * Upload tab. Moved from document-management.tsx; its debug logging is left out.
 */
export function useDocumentUpload(): DocumentUpload {
  const fileInputRef = useRef<HTMLInputElement>(null)
  const uploadDocumentMutation = useUploadDocument()

  const uploadFiles = async (files: FileList | null, teamAccess?: string[]) => {
    if (!files || files.length === 0) return
    try {
      for (let i = 0; i < files.length; i++) {
        await uploadDocumentMutation.mutateAsync({
          file: files[i],
          metadata: { description: '', tags: [], team_access: teamAccess || [] },
        })
      }
      // Reset file input
      if (fileInputRef.current) fileInputRef.current.value = ''
    } catch (error) {
      // The mutation hook shows the person the failure; the detail goes to the console.
      console.error('[DocumentManagement] Upload error:', error)
    }
  }

  // Every provider uploads to Automatos storage: an upload straight to a cloud provider is not built, as before.
  const uploadFromProvider = (files: FileList, _providerId: string, _connectionId?: number, teamAccess?: string[]) =>
    uploadFiles(files, teamAccess)

  return {
    fileInputRef,
    uploading: uploadDocumentMutation.isLoading,
    uploadFiles,
    uploadFromProvider,
    onFileInputChange: (event) => void uploadFiles(event.target.files),
  }
}
