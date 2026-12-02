'use client'

/**
 * PRD-286 Wave 3 — what the agent Tools tab lists with tick boxes: the workspace's connected apps
 * (`GET /api/tools/connected`, the cache the Tools page shares), and this agent's own apps that
 * are not connected (an installed agent can have them), marked so, each with Connect.
 *
 * An app is "not connected" when the workspace's list does not have it, so a connect made here
 * moves it up at once, without a fresh read of the agent (which would reset an unsaved form).
 *
 * PRD-286 W5: the same read names the apps whose sign-in expired (`needs_connecting`, reason
 * `expired`); the tab marks those "Sign-in expired" and their Connect reads Reconnect. No other request.
 */
import { useMemo } from 'react'

import { useWorkspaceApps } from '@/hooks/use-tools-api'
import { expiredAppNames } from '@/lib/tools/app-types'
import { assignedPickerApp, listedPickerApp } from './agent-tool'
import type { AgentAssignedTool, PickerApp } from './agent-tool'

export interface PickerLists {
  /** Connected apps, A to Z by display name. */
  readonly connected: readonly PickerApp[]
  /** This agent's apps the workspace has not connected. */
  readonly notConnected: readonly PickerApp[]
  /** Every app name the tab lists, upper-cased: the search leaves these out. */
  readonly listedNames: ReadonlySet<string>
  /** The apps whose sign-in expired, upper-cased. */
  readonly expiredNames: ReadonlySet<string>
  readonly loading: boolean
}

const byName = (a: PickerApp, b: PickerApp) => a.displayName.localeCompare(b.displayName)

export function usePickerLists(agentTools: readonly AgentAssignedTool[]): PickerLists {
  const { data, isLoading } = useWorkspaceApps()
  return useMemo(() => {
    const live = (data?.apps ?? []).map(listedPickerApp)
    const liveNames = new Set(live.map((app) => app.name.toUpperCase()))
    const own = agentTools.filter((tool) => !liveNames.has(tool.name.toUpperCase()))
    // The agent read says connected, but the workspace's list has not caught up: still connected.
    const ownConnected = own.filter((tool) => tool.connected === true).map(assignedPickerApp)
    const notConnected = own.filter((tool) => tool.connected !== true).map(assignedPickerApp)
    const connected = [...live, ...ownConnected].sort(byName)
    const listedNames = new Set([...connected, ...notConnected].map((app) => app.name.toUpperCase()))
    const expiredNames = expiredAppNames(data?.needs_connecting ?? [])
    return { connected, notConnected, listedNames, expiredNames, loading: isLoading }
  }, [data, isLoading, agentTools])
}
