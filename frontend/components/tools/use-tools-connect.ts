'use client'

/**
 * PRD-286 Wave 2 — Connect on Tools & Integrations: the shared hook (hooks/use-connect-app.ts) with
 * the page's own words. The sign-in window opens on the click (`blank-first`) and, when the browser
 * blocks it anyway, this page goes to the sign-in itself, as it always has.
 *
 * Who may connect is the owner and admin roles (`workspace:manage` on the connect route): the same
 * test the Themes and Automatos Cloud panels use (`isWorkspaceManager`).
 */
import { useCallback } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import { useWorkspace } from '@/components/workspace-provider'
import type { Workspace } from '@/components/workspace-provider'
import { useConnectApp } from '@/hooks/use-connect-app'
import type { ConnectAppControl, ConnectOutcome } from '@/hooks/use-connect-app'
import { WORKSPACE_APPS_KEY, fetchWorkspaceApps } from '@/hooks/use-tools-api'
import { sameApp } from './app-view'
import { handleComposioConnectedMessage } from './composio-connection-message'
import { CONNECT_FAILED, SIGN_IN_STILL_WAITING, SIGN_IN_UNFINISHED, stillWaitingMessage, unfinishedMessage } from './copy'

/** Whether this person may connect and disconnect apps: yes (a workspace owner or admin), no, or
 * not known yet (the workspace and its role are still loading). */
export type ConnectPermission = 'yes' | 'no' | 'unknown'

/** The permission from the workspace provider's state: unknown while it loads, so an owner never
 * reads "Ask an owner or admin" first; no when it loaded without a workspace. */
export function connectPermission(role: Workspace['role'] | undefined, loading: boolean): ConnectPermission {
  if (loading) return 'unknown'
  return isWorkspaceManager(role) ? 'yes' : 'no'
}

export function useCanConnectApps(): ConnectPermission {
  const { workspace, isLoading } = useWorkspace()
  return connectPermission(workspace?.role, isLoading)
}

/** Whether `app` is connected now: the workspace's apps, read fresh into their shared cache, so
 * every list of them (the Tools page, the agent Tools tab) shows the answer. */
export function useCheckConnected(): (app: string) => Promise<boolean> {
  const queryClient = useQueryClient()
  return useCallback(async (app: string) => {
    const answer = await queryClient.fetchQuery({ queryKey: WORKSPACE_APPS_KEY, queryFn: fetchWorkspaceApps, staleTime: 0 })
    return answer.apps.some((connected) => sameApp(connected.app_name, app))
  }, [queryClient])
}

export function useToolsConnect(onConnected?: (appName: string, label: string) => void): ConnectAppControl {
  const queryClient = useQueryClient()
  const checkConnected = useCheckConnected()

  const onSettled = useCallback((app: string, outcome: ConnectOutcome, label: string) => {
    void announce(outcome, label, queryClient)
    if (outcome.kind === 'connected') onConnected?.(app, label)
  }, [queryClient, onConnected])

  return useConnectApp({ windowMode: 'blank-first', checkConnected, onSettled })
}

/** Says how a connect came out. Connected refreshes the lists, so the app moves to Your apps. */
async function announce(outcome: ConnectOutcome, label: string, queryClient: ReturnType<typeof useQueryClient>) {
  switch (outcome.kind) {
    case 'connected':
      return handleComposioConnectedMessage({ app: label, connected: true }, { queryClient, toast })
    case 'ended':
      return handleComposioConnectedMessage({ app: label, connected: false }, { queryClient, toast })
    case 'unfinished':
      toast(SIGN_IN_UNFINISHED, { description: unfinishedMessage(label) })
      return
    case 'slow':
      toast(SIGN_IN_STILL_WAITING, { description: stillWaitingMessage(label) })
      return
    case 'failed':
      toast.error(CONNECT_FAILED, { description: outcome.message })
      return
    case 'redirected':
    case 'blocked': // the Tools page goes to the sign-in instead (`whenBlocked` defaults to `go-there`)
      return
  }
}
