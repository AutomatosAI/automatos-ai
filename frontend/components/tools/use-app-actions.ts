'use client'

/**
 * PRD-286 Wave 2 · PRD-318 US-101 — an app's tools for its details popup, from
 * `GET /api/tools/{app}/actions` (one read for both modes). For a connected app the switches
 * change a local copy; Save Changes writes `disabled_actions` (and `actions` for compatibility)
 * with `POST /api/tools/{app}/actions`.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import type { AppAction } from '@/lib/tools/app-types'

const ACTIONS_STALE_MS = 60 * 1000

export function appActionsPath(appName: string): string {
  return `/api/tools/${encodeURIComponent(appName)}/actions`
}

function appActionsReadPath(appName: string): string {
  return `${appActionsPath(appName)}?include_meta=true`
}

interface ParsedAppActions {
  readonly actions: AppAction[]
  readonly legacySwitchesUnreviewed: boolean
  readonly storedDisabled: readonly string[]
}

function parseActionRows(rows: readonly unknown[]): AppAction[] {
  return rows
    .filter((a): a is Record<string, unknown> => typeof (a as Record<string, unknown>)?.name === 'string' && (a as Record<string, unknown>).name !== '')
    .map((a) => ({
      name: String(a.name),
      display_name: typeof a.display_name === 'string' ? a.display_name : null,
      description: typeof a.description === 'string' ? a.description : null,
      enabled: Boolean(a.enabled),
    }))
}

function parseActionsResponse(answer: unknown): ParsedAppActions {
  if (Array.isArray(answer)) {
    return {
      actions: parseActionRows(answer),
      legacySwitchesUnreviewed: answer.some((a) => Boolean((a as Record<string, unknown>)?.legacy_switches_unreviewed)),
      storedDisabled: [],
    }
  }
  if (answer && typeof answer === 'object' && Array.isArray((answer as Record<string, unknown>).actions)) {
    const obj = answer as Record<string, unknown>
    const storedDisabled = Array.isArray(obj.disabled_actions)
      ? obj.disabled_actions.filter((n): n is string => typeof n === 'string' && n.trim() !== '')
      : []
    return {
      actions: parseActionRows(obj.actions as unknown[]),
      legacySwitchesUnreviewed: Boolean(obj.legacy_switches_unreviewed),
      storedDisabled,
    }
  }
  return { actions: [], legacySwitchesUnreviewed: false, storedDisabled: [] }
}

export async function fetchAppActions(appName: string): Promise<ParsedAppActions> {
  return parseActionsResponse(await apiClient.get<unknown>(appActionsReadPath(appName)))
}

export interface AppActionsState {
  readonly actions: readonly AppAction[]
  readonly legacySwitchesUnreviewed: boolean
  readonly loading: boolean
  readonly canSave: boolean
  readonly toggle: (name: string) => void
  readonly setAll: (enabled: boolean) => void
  /** Writes the switched-off list; resolves with how many are on. */
  readonly save: () => Promise<number>
}

export function useAppActions(appName: string | null, open: boolean): AppActionsState {
  const queryClient = useQueryClient()
  const { data, isLoading, isError } = useQuery({
    queryKey: ['tools', 'actions', appName],
    queryFn: () => fetchAppActions(appName ?? ''),
    enabled: open && !!appName,
    staleTime: ACTIONS_STALE_MS,
  })
  const [switched, setSwitched] = useState<Readonly<Record<string, boolean>>>({})
  useEffect(() => setSwitched({}), [appName, data])

  const actions = useMemo(
    () => (data?.actions ?? []).map((a) => (a.name in switched ? { ...a, enabled: switched[a.name] } : a)),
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
    const displayedNames = new Set(actions.map((a) => a.name.toUpperCase()))
    const preservedOff = (data?.storedDisabled ?? []).filter((name) => !displayedNames.has(name.toUpperCase()))
    const off = Array.from(new Set([...preservedOff, ...actions.filter((a) => !a.enabled).map((a) => a.name)]))
    await apiClient.post(appActionsPath(appName ?? ''), { actions: on, disabled_actions: off })
    await queryClient.invalidateQueries({ queryKey: ['tools', 'actions', appName] })
    return on.length
  }, [actions, appName, data?.storedDisabled, queryClient])

  return {
    actions,
    legacySwitchesUnreviewed: Boolean(data?.legacySwitchesUnreviewed),
    loading: open && !!appName && isLoading,
    canSave: open && !!appName && !isLoading && !isError && data !== undefined,
    toggle,
    setAll,
    save,
  }
}
