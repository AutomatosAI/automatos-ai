/**
 * PRD-300 §5.13 (US-209, US-213) — the figures of a document that is not saved: `POST /api/dashboards/draft` checks
 * the document as a save would and answers its read, storing nothing. A mutation, since each draft is asked for once
 * when it arrives; its answer is kept under the workspace's draft key so a second screen reads the same figures. A
 * refusal (422, the check's sentence) is not toasted: the draft's screen says it.
 */
import { useMutation, useQueryClient } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import type { DraftAnswer, PageMessage } from '@/lib/dashboards/types'
import { dashboardKeys, useDashboardsScope } from './use-dashboards'

export interface DraftDashboardInput {
  readonly document: PageMessage
  /** The dashboard a change is drafted against. */
  readonly dashboardId?: string
}

/** Asks for a draft's figures. */
export function useDashboardDraft() {
  const queryClient = useQueryClient()
  const { ws } = useDashboardsScope()
  return useMutation<DraftAnswer, unknown, DraftDashboardInput>({
    mutationFn: ({ document, dashboardId }) => apiClient.draftDashboard(document, dashboardId),
    onSuccess: (answer) => {
      queryClient.setQueryData(dashboardKeys.draft(ws), answer)
    },
  })
}
