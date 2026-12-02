'use client'

/**
 * PRD-286 Wave 2 — an app's tools for its details popup, from `GET /api/tools/{app}/actions` (one
 * read for both modes). For a connected app the switches change a local copy; Save Changes writes
 * the switched-on list with `POST /api/tools/{app}/actions`, as the Tools popup always has.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import type { AppAction } from '@/lib/tools/app-types'

const ACTIONS_STALE_MS = 60 * 1000

export function appActionsPath(appName: string): string {
  return `/api/tools/${encodeURIComponent(appName)}/actions`
}

function actionsOf(answer: unknown): AppAction[] {
  if (!Array.isArray(answer)) return []
  return answer
    .filter((a) => typeof a?.name === 'string' && a.name !== '')
    .map((a) => ({ name: a.name, display_name: a.display_name ?? null, description: a.description ?? null, enabled: !!a.enabled }))
}

export async function fetchAppActions(appName: string): Promise<AppAction[]> {
  return actionsOf(await apiClient.get<unknown>(appActionsPath(appName)))
}

export interface AppActionsState {
  readonly actions: readonly AppAction[]
  readonly loading: boolean
  readonly toggle: (name: string) => void
  readonly setAll: (enabled: boolean) => void
  /** Writes the switched-on list; resolves with how many are on. */
  readonly save: () => Promise<number>
}

export function useAppActions(appName: string | null, open: boolean): AppActionsState {
  const queryClient = useQueryClient()
  const { data, isLoading } = useQuery({
    queryKey: ['tools', 'actions', appName],
    queryFn: () => fetchAppActions(appName ?? ''),
    enabled: open && !!appName,
    staleTime: ACTIONS_STALE_MS,
  })
  const [switched, setSwitched] = useState<Readonly<Record<string, boolean>>>({})
  useEffect(() => setSwitched({}), [appName, data])

  const actions = useMemo(
    () => (data ?? []).map((a) => (a.name in switched ? { ...a, enabled: switched[a.name] } : a)),
    [data, switched],
  )
  const toggle = useCallback((name: string) => {
    const current = actions.find((a) => a.name === name)
    if (current) setSwitched((prev) => ({ ...prev, [name]: !current.enabled }))
  }, [actions])
  const setAll = useCallback((enabled: boolean) => {
    setSwitched(Object.fromEntries(actions.map((a) => [a.name, enabled])))
  }, [actions])
  const save = useCallback(async () => {
    const on = actions.filter((a) => a.enabled).map((a) => a.name)
    await apiClient.post(appActionsPath(appName ?? ''), { actions: on })
    await queryClient.invalidateQueries({ queryKey: ['tools', 'actions', appName] })
    return on.length
  }, [actions, appName, queryClient])

  return { actions, loading: open && !!appName && isLoading, toggle, setAll, save }
}
