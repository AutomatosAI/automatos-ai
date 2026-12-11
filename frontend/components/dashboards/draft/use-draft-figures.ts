'use client'

/**
 * PRD-300 §5.13 (US-213, US-214) — a draft's figures, read once for each draft the screen shows
 * (`POST /api/dashboards/draft` through Data's `useDashboardDraft`). A new draft asks again; the mutation's own state
 * is the latest ask's, so an answer to an older draft is never drawn. A refusal (422) is the server's sentence, and
 * then nothing is drawn. The figures go to the screen only: nothing here is sent anywhere else.
 */
import { useEffect } from 'react'

import { useDashboardDraft } from '@/hooks/use-dashboard-draft'
import type { DraftAnswer, PageMessage } from '@/lib/dashboards/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

export interface DraftFigures {
  /** The checked document and its message with the figures, once read. */
  readonly answer: DraftAnswer | null
  /** The server's sentence when it refused the draft. */
  readonly refused: string | null
  readonly loading: boolean
}

export function useDraftFigures(document: PageMessage | null, dashboardId?: string): DraftFigures {
  const draft = useDashboardDraft()
  const { mutate, reset } = draft
  useEffect(() => {
    if (document === null) reset()
    else mutate({ document, dashboardId })
  }, [document, dashboardId, mutate, reset])
  return {
    answer: document === null ? null : draft.data ?? null,
    refused: draft.isError ? themeErrorMessage(draft.error) : null,
    loading: document !== null && (draft.isLoading || draft.isIdle),
  }
}
