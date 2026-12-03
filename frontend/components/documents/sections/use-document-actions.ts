'use client'

import { useState } from 'react'

import { useDeleteDocument } from '@/hooks/use-document-api'

import type { BackendDocument } from './types'

export interface DocumentToDelete {
  readonly id: number
  readonly filename: string
}

export interface DocumentActions {
  /** The document whose details dialog is open, or null. */
  readonly detailsId: number | null
  readonly detailsOpen: boolean
  readonly toDelete: DocumentToDelete | null
  readonly deleteOpen: boolean
  /** Opens the details of any document (a search result may be outside the filtered list). */
  readonly showDetails: (documentId: number) => void
  /** Opens the details of a document in the current list; any other id is logged and ignored. */
  readonly openListedDetails: (documentId: number) => void
  readonly closeDetails: () => void
  readonly askDelete: (documentId: number, filename: string) => void
  readonly closeDelete: () => void
  readonly confirmDelete: (documentId: number) => Promise<void>
}

/**
 * The Documents section's document dialogs: details and delete. Moved from document-management.tsx, where the same
 * state sat beside every other section's.
 */
export function useDocumentActions(documents: readonly BackendDocument[]): DocumentActions {
  const [detailsId, setDetailsId] = useState<number | null>(null)
  const [toDelete, setToDelete] = useState<DocumentToDelete | null>(null)
  const [dialogs, setDialogs] = useState({ details: false, delete: false })
  const deleteDocumentMutation = useDeleteDocument()

  const showDetails = (documentId: number) => {
    setDetailsId(documentId)
    setDialogs((open) => ({ ...open, details: true }))
  }
  const closeDelete = () => {
    setDialogs((open) => ({ ...open, delete: false }))
    setToDelete(null)
  }
  const confirmDelete = async (documentId: number) => {
    try {
      await deleteDocumentMutation.mutateAsync(documentId.toString())
      closeDelete()
    } catch (error) {
      // The mutation hook shows the person the failure; the detail goes to the console.
      console.error('Error deleting document:', error)
    }
  }

  return {
    detailsId,
    detailsOpen: dialogs.details,
    toDelete,
    deleteOpen: dialogs.delete,
    showDetails,
    openListedDetails: (documentId) => {
      if (documents.some((doc) => doc.id === documentId)) showDetails(documentId)
      else console.error('Document not found:', documentId)
    },
    closeDetails: () => {
      setDialogs((open) => ({ ...open, details: false }))
      setDetailsId(null)
    },
    askDelete: (id, filename) => {
      setToDelete({ id, filename })
      setDialogs((open) => ({ ...open, delete: true }))
    },
    closeDelete,
    confirmDelete,
  }
}
