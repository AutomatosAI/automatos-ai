/** The Processing tab's words (PRD-315 2.16, 3.7). Each says only what the counts bear out. */
import type { DocumentCounts } from '../sections/document-status'

export const FAILED_WITHOUT_REASON = 'Processing failed'

export const NO_DOCUMENTS = 'No documents yet'
export const NO_TEAM_DOCUMENTS = 'No documents for this team yet'
export const NO_DOCUMENTS_HINT = 'Upload a file and watch it being read here. Your agents can search it once it is done.'

export const PROGRESS_UNREAD = 'Unable to load the documents'

/** Why nothing waits: what is still being worked on or has failed is named, and "all done" is said only when it is so. */
export function queueEmptyText({ processing, failed }: DocumentCounts): string {
  const elsewhere = [
    processing.count > 0 ? `${processing.count.toLocaleString()} being processed now` : null,
    failed.count > 0 ? `${failed.count.toLocaleString()} failed` : null,
  ].filter((part) => part !== null)
  return elsewhere.length > 0 ? `No document is waiting: ${elsewhere.join(', ')}.` : 'Every document has been processed.'
}

/** "12 failed", for the tab's label. */
export function failedLabel(failed: number): string {
  return `${failed.toLocaleString()} failed`
}
