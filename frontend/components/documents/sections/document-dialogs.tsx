'use client'

import { DeleteConfirmationModal } from '../delete-confirmation-modal'
import { DocumentDetailsModal } from '../document-details-modal'

import { downloadDocument } from './download-document'
import type { BackendDocument } from './types'
import type { DocumentActions } from './use-document-actions'

interface DocumentDialogsProps {
  readonly documents: readonly BackendDocument[]
  readonly actions: DocumentActions
}

/** The Documents section's details and delete dialogs. Moved from document-management.tsx. */
export function DocumentDialogs({ documents, actions }: DocumentDialogsProps) {
  return (
    <>
      {/* Document Details Modal */}
      <DocumentDetailsModal
        documentId={actions.detailsId}
        open={actions.detailsOpen}
        onClose={actions.closeDetails}
        onDownload={downloadDocument}
        onDelete={(id) => {
          const doc = documents.find((d) => d.id === id)
          if (doc) {
            actions.askDelete(id, doc.filename)
          }
        }}
      />

      {/* Delete Confirmation Modal */}
      <DeleteConfirmationModal
        documentId={actions.toDelete?.id || null}
        filename={actions.toDelete?.filename || ''}
        open={actions.deleteOpen}
        onClose={actions.closeDelete}
        onConfirm={actions.confirmDelete}
      />
    </>
  )
}
