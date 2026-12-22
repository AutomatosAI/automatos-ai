/**
 * PRD-300 §5.10 (US-209) — every write of a dashboard: make one, save a version, change its title or who can see it,
 * delete it, ask for a refresh, approve or refuse a version that waits, and show a version shown before again.
 *
 * Each write's answer is put in the cache: merged into the cached read (`setQueryData`), so the bar and the notices
 * redraw at once; then the read is asked for again, since a version shown now has new figures. Making and saving do
 * not toast a refusal: the screen that saves shows the server's sentence beside what was not saved. The others toast
 * it (`themeErrorMessage`), except a refresh asked for again inside a minute (429): that is no error, and
 * `retryAfter` gives the seconds to wait from the answer's `Retry-After`.
 */
import { useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { apiClient } from '@/lib/api-client'
import { retryAfterSeconds } from '@/lib/dashboards/requests'
import type {
  DashboardAnswer,
  DashboardChange,
  DashboardListItem,
  DashboardSettings,
  DeletedAnswer,
  NewDashboard,
  PageMessage,
  RefreshAnswer,
} from '@/lib/dashboards/types'
import { themeErrorMessage } from '@/lib/theme-host/api'
import { dashboardKeys, useDashboardsScope } from './use-dashboards'

export interface SaveDashboardVersionInput {
  readonly document: PageMessage
  readonly note?: string
  /** The shown version the change was made from: the save is refused (409) when someone saved since. */
  readonly baseVersion?: string | null
}

export interface DecideDashboardInput {
  readonly versionId: string
  readonly decision: 'approve' | 'refuse'
}

export interface RestoreDashboardInput {
  readonly versionId: string
  readonly note?: string
  /** The version shown when the person chose to go back: refused (409) when someone saved since. */
  readonly baseVersion?: string | null
}

function toastRefusal(error: unknown): void {
  toast.error(themeErrorMessage(error))
}

/** A write's answer merged into the cached read, then the read and the list asked for again. */
function usePutChange() {
  const queryClient = useQueryClient()
  const { ws } = useDashboardsScope()
  return (change: DashboardChange) => {
    const key = dashboardKeys.one(ws, change.dashboard.id)
    queryClient.setQueryData<DashboardAnswer>(key, (cached) => (cached === undefined ? cached : { ...cached, ...change }))
    void queryClient.invalidateQueries({ queryKey: key })
    void queryClient.invalidateQueries({ queryKey: dashboardKeys.list(ws) })
  }
}

/** Makes a dashboard and its first version (a manager); `made_by_auto` for a draft Auto handed over. */
export function useMakeDashboard() {
  const putChange = usePutChange()
  return useMutation<DashboardChange, unknown, NewDashboard>({
    mutationFn: (body) => apiClient.makeDashboard(body),
    onSuccess: putChange,
  })
}

/** Saves a version: shown at once, or waiting for another manager where the edition asks. */
export function useSaveDashboardVersion(id: string) {
  const putChange = usePutChange()
  return useMutation<DashboardChange, unknown, SaveDashboardVersionInput>({
    mutationFn: ({ document, note, baseVersion }) => apiClient.saveDashboardVersion(id, document, note, baseVersion),
    onSuccess: putChange,
  })
}

/** Changes the title or who can see it. */
export function useChangeDashboard(id: string) {
  const putChange = usePutChange()
  return useMutation<DashboardChange, unknown, DashboardSettings>({
    mutationFn: (settings) => apiClient.changeDashboard(id, settings),
    onSuccess: putChange,
    onError: toastRefusal,
  })
}

/** Deletes the dashboard with its versions and stored figures; it leaves the list at once. */
export function useDeleteDashboard(id: string) {
  const queryClient = useQueryClient()
  const { ws } = useDashboardsScope()
  return useMutation<DeletedAnswer, unknown, void>({
    mutationFn: () => apiClient.deleteDashboard(id),
    onSuccess: (answer) => {
      queryClient.setQueryData<readonly DashboardListItem[]>(dashboardKeys.list(ws), (list) =>
        list?.filter((item) => item.id !== answer.deleted),
      )
      queryClient.removeQueries({ queryKey: dashboardKeys.one(ws, answer.deleted) })
    },
    onError: toastRefusal,
  })
}

/** Approves or refuses the version that waits (another manager's, never one's own). */
export function useDecideDashboardVersion(id: string) {
  const putChange = usePutChange()
  return useMutation<DashboardChange, unknown, DecideDashboardInput>({
    mutationFn: ({ versionId, decision }) => apiClient.decideDashboardVersion(id, versionId, decision),
    onSuccess: putChange,
    onError: toastRefusal,
  })
}

/** Shows a version shown before again, saved as a new version (and waiting where the edition asks). */
export function useRestoreDashboardVersion(id: string) {
  const putChange = usePutChange()
  return useMutation<DashboardChange, unknown, RestoreDashboardInput>({
    mutationFn: ({ versionId, note, baseVersion }) => apiClient.restoreDashboardVersion(id, versionId, note, baseVersion),
    onSuccess: putChange,
    onError: toastRefusal,
  })
}

/**
 * Asks for new figures now. `retryAfter` is the seconds to wait when the server says it is too soon (429), or null;
 * asking again clears it.
 */
export function useRefreshDashboard(id: string) {
  const queryClient = useQueryClient()
  const { ws } = useDashboardsScope()
  const [retryAfter, setRetryAfter] = useState<number | null>(null)
  const mutation = useMutation<RefreshAnswer, unknown, void>({
    mutationFn: () => apiClient.refreshDashboard(id),
    onMutate: () => setRetryAfter(null),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: dashboardKeys.data(ws, id) })
    },
    onError: (error) => {
      const seconds = retryAfterSeconds(error)
      if (seconds === null) toastRefusal(error)
      else setRetryAfter(seconds)
    },
  })
  return { ...mutation, retryAfter }
}
