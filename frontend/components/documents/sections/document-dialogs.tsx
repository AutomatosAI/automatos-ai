'use client'

import { DeleteConfirmationModal } from '../delete-confirmation-modal'
import { DocumentDetailsModal } from '../document-details-modal'

import { downloadDocument } from './download-document'
import type { DocumentActions } from './use-document-actions'

interface DocumentDialogsProps {
  readonly actions: DocumentActions
}

/** The Documents section's details and delete dialogs. Moved from document-management.tsx. */
export function DocumentDialogs({ actions }: DocumentDialogsProps) {
  return (
    <>
      {/* Document Details Modal. One per document: nothing of the last one, or of its late answer, is shown for this one. */}
      <DocumentDetailsModal
        key={actions.detailsId ?? 'none'}
        documentId={actions.detailsId}
        open={actions.detailsOpen}
        onClose={actions.closeDetails}
        onDownload={downloadDocument}
        // The dialog names the document it shows, which may be one the page has not listed
        onDelete={actions.askDelete}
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
