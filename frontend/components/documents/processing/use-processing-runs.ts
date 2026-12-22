'use client'

import { useState } from 'react'
import { toast } from 'sonner'

import { useStartProcessing } from '@/hooks/use-document-api'
import { useRefreshDocumentLists } from '@/hooks/use-document-lists'
import { logger } from '@/lib/logger'

export interface ProcessingRuns {
  /** Reads the documents and their counts again. A failed read tells the person and is not thrown. */
  readonly refresh: () => Promise<void>
  /** Starts one document's processing, or runs a failed one again, then reads the documents again. */
  readonly run: (documentId: number) => void
  readonly refreshing: boolean
  /** A read or a start is in flight: the buttons wait for it. */
  readonly busy: boolean
}

/** The Processing tab's two actions. `onRefreshDocuments` is the page's one read of its documents (PRD-291 §4.11). */
export function useProcessingRuns(onRefreshDocuments?: () => Promise<unknown>): ProcessingRuns {
  const [refreshing, setRefreshing] = useState(false)
  const startProcessing = useStartProcessing()
  const refreshLists = useRefreshDocumentLists()

  const refresh = async () => {
    setRefreshing(true)
    try {
      await Promise.all([onRefreshDocuments?.(), refreshLists()])
    } catch (error) {
      logger.error('Failed to refresh documents', error)
      toast.error('Could not refresh the documents')
    } finally {
      setRefreshing(false)
    }
  }

  const start = async (documentId: number) => {
    try {
      // As text: the hook starts one document only when it is given text, and anything else starts none.
      await startProcessing.mutateAsync(String(documentId))
    } catch {
      // useStartProcessing has logged the error and shown the person its message
      return
    }
    await refresh()
  }

  return {
    refresh,
    run: (documentId) => void start(documentId),
    refreshing,
    busy: refreshing || startProcessing.isLoading,
  }
}
