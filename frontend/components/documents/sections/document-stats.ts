import { Database, FileText, FolderOpen, History } from 'lucide-react'

import type { BackendDocument } from './types'

const BYTES_PER_MB = 1024 * 1024
const MB_PER_GB = 1024
const MS_PER_HOUR = 3600000
const PENDING_STATUSES = new Set(['pending', 'processing', 'uploading'])

/** The time a document last changed, as the Last Sync card reads it. */
function changedAt(doc: BackendDocument): number {
  return new Date(doc.updated_at || doc.created_at || 0).getTime()
}

/**
 * The Knowledge Base's four number cards (Documents, Processing Status, Storage Used, Last Sync), worked out from the
 * documents the page lists. Moved unchanged from document-management.tsx; PRD-291 §4.11 removes the cards later.
 */
export function documentStatCards(documents: readonly BackendDocument[]) {
  const totalDocs = documents.length
  const pendingDocs = documents.filter((d) => PENDING_STATUSES.has((d.status || '').toLowerCase())).length
  const failedDocs = documents.filter((d) => (d.status || '').toLowerCase() === 'failed').length
  const totalSizeBytes = documents.reduce((sum, d) => sum + (d.file_size || 0), 0)
  const sizeInMB = totalSizeBytes / BYTES_PER_MB
  const sizeDisplay = sizeInMB < MB_PER_GB ? `${sizeInMB.toFixed(1)} MB` : `${(sizeInMB / MB_PER_GB).toFixed(1)} GB`

  // Find last sync time from most recently updated document
  const lastSyncDoc = documents.filter((d) => d.updated_at || d.created_at).sort((a, b) => changedAt(b) - changedAt(a))[0]
  const lastSyncDate = lastSyncDoc ? new Date(changedAt(lastSyncDoc)) : null
  const lastSyncDisplay = lastSyncDate ? `${Math.floor((Date.now() - lastSyncDate.getTime()) / MS_PER_HOUR)}h ago` : 'Never'

  return [
    {
      label: 'Documents',
      value: totalDocs.toString(),
      change: `${totalDocs} total`,
      icon: FileText,
      iconColor: 'text-[hsl(var(--info))]',
      globalIconKey: 'global_document',
    },
    {
      label: 'Processing Status',
      value: pendingDocs > 0 ? `${pendingDocs} pending` : 'All done',
      change: failedDocs > 0 ? `${failedDocs} failed` : 'No errors',
      icon: Database,
      iconColor: pendingDocs > 0 ? 'text-[hsl(var(--warning))]' : 'text-[hsl(var(--success))]',
    },
    {
      label: 'Storage Used',
      value: sizeDisplay,
      change: `Across ${totalDocs} files`,
      icon: FolderOpen,
      iconColor: 'text-primary',
      globalIconKey: 'global_storage',
    },
    {
      label: 'Last Sync',
      value: lastSyncDisplay,
      change: lastSyncDate ? lastSyncDate.toLocaleDateString() : 'No documents',
      icon: History,
      iconColor: 'text-[hsl(var(--agent))]',
    },
  ]
}
