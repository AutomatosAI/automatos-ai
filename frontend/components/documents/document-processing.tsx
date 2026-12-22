'use client'

import { FileText, Upload } from 'lucide-react'

import { EmptyState, ErrorState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { useDocumentTotals } from '@/hooks/use-document-lists'
import { useProcessingQueueWebSocket } from '@/hooks/use-processing-queue-websocket'

import { LoadingRows } from './processing/listed-documents'
import { LiveIndicator } from './processing/live-indicator'
import { NO_DOCUMENTS, NO_DOCUMENTS_HINT, NO_TEAM_DOCUMENTS, PROGRESS_UNREAD } from './processing/processing-copy'
import { ProcessingLists } from './processing/processing-lists'
import { ProcessingStats } from './processing/processing-stats'
import { useProcessingRuns } from './processing/use-processing-runs'
import { documentCounts } from './sections/document-status'

interface DocumentProcessingProps {
  /** The page's team filter, or null for all teams. */
  readonly team: string | null
  readonly onDocumentSelect: (documentId: number) => void
  /** Reads the page's documents again: the one read the Knowledge Base page makes (useDocuments' refetch). */
  readonly onRefreshDocuments?: () => Promise<unknown>
  readonly onOpenUpload: () => void
  /** False for a viewer: Upload is disabled, as in the page's head. */
  readonly canEdit: boolean
}

/** Before the first document: the one card with the button that brings one, in place of figures at zero (PRD-315 3.7). */
function NoDocuments({ team, onOpenUpload, canEdit }: Pick<DocumentProcessingProps, 'team' | 'onOpenUpload' | 'canEdit'>) {
  return (
    <Card className="glass-card">
      <EmptyState
        icon={FileText}
        title={team === null ? NO_DOCUMENTS : NO_TEAM_DOCUMENTS}
        description={NO_DOCUMENTS_HINT}
        action={(
          <Button onClick={onOpenUpload} disabled={!canEdit} title={canEdit ? undefined : 'Viewers have read-only access'}>
            <Upload className="w-4 h-4 mr-2" />
            Upload documents
          </Button>
        )}
      />
    </Card>
  )
}

/**
 * The Processing tab: the queue's figures and the four lists. The counts and the lists come from the server, so a
 * document the page has not loaded is counted and can be reached (PRD-315 2.16, 3.3, 3.8).
 */
export function DocumentProcessing({ team, onDocumentSelect, onRefreshDocuments, onOpenUpload, canEdit }: DocumentProcessingProps) {
  const { queueStatus, isConnected, lastUpdate, isLoading } = useProcessingQueueWebSocket()
  const totals = useDocumentTotals(team)
  const runs = useProcessingRuns(onRefreshDocuments)

  if (isLoading || totals.isLoading) return <LoadingRows />
  if (totals.data === undefined) {
    return <ErrorState title={PROGRESS_UNREAD} error={totals.error} onRetry={() => void totals.refetch()} />
  }
  if (totals.data.total === 0) return <NoDocuments team={team} onOpenUpload={onOpenUpload} canEdit={canEdit} />

  const counts = documentCounts(totals.data.statuses)
  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold">Document Processing</h2>
          <p className="text-muted-foreground">Real-time processing pipeline and queue management</p>
        </div>
        <LiveIndicator isConnected={isConnected} lastUpdate={lastUpdate} />
      </div>
      <ProcessingStats queue={queueStatus} processing={queueStatus?.processing?.length || counts.processing.count} />
      <ProcessingLists team={team} counts={counts} queue={queueStatus} runs={runs} onOpenDocument={onDocumentSelect} />
    </div>
  )
}
