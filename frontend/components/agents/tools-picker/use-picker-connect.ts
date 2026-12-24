'use client'

/**
 * PRD-286 Wave 3 — Connect from the agent Tools tab: the shared connect (hooks/use-connect-app.ts)
 * with the window opened on the click, and a blocked window reported, never followed: the agent
 * form around the tab may be unsaved, so this page never navigates away.
 *
 * A connect that worked refreshes the workspace's apps (the app moves to the connected list) and
 * hands the app to `onConnected`, which ticks it for this agent. Nothing else is read again: a
 * fresh agent read would reset the form.
 */
import { useCallback, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'

import { useCheckConnected } from '@/components/tools/use-tools-connect'
import { useConnectApp } from '@/hooks/use-connect-app'
import type { ConnectOutcome } from '@/hooks/use-connect-app'
import { WORKSPACE_APPS_KEY } from '@/hooks/use-tools-api'
import type { PickerApp } from './agent-tool'
import { didNotFinish, nowConnected, popUpsBlocked, stillWaiting } from './picker-copy'

export interface PickerNotice {
  readonly tone: 'done' | 'problem'
  readonly text: string
}

export interface PickerConnect {
  /** The app being connected, or null. */
  readonly connecting: string | null
  readonly connect: (app: PickerApp) => void
  /** The one line that says how the last connect came out. */
  readonly notice: PickerNotice | null
  /** The person moved on (typed in the search, changed a tick): the line has had its moment. */
  readonly clearNotice: () => void
}

export function noticeFor(outcome: ConnectOutcome, label: string): PickerNotice | null {
  switch (outcome.kind) {
    case 'connected':
      return { tone: 'done', text: nowConnected(label) }
    case 'ended':
    case 'unfinished':
      return { tone: 'problem', text: didNotFinish(label) }
    case 'failed':
      return { tone: 'problem', text: outcome.message }
    case 'blocked':
      return { tone: 'problem', text: popUpsBlocked(label) }
    case 'slow':
      return { tone: 'problem', text: stillWaiting(label) }
    case 'redirected':
      return null
  }
}

export function usePickerConnect(onConnected: (app: string) => void): PickerConnect {
  const queryClient = useQueryClient()
  const checkConnected = useCheckConnected()
  const [notice, setNotice] = useState<PickerNotice | null>(null)

  const onSettled = useCallback((app: string, outcome: ConnectOutcome, label: string) => {
    setNotice(noticeFor(outcome, label))
    if (outcome.kind !== 'connected') return
    onConnected(app)
    void queryClient.invalidateQueries({ queryKey: WORKSPACE_APPS_KEY })
  }, [onConnected, queryClient])

  const control = useConnectApp({ windowMode: 'blank-first', whenBlocked: 'say-so', checkConnected, onSettled })
  const { connect: start } = control
  const connect = useCallback((app: PickerApp) => {
    setNotice(null)
    start(app.name, app.displayName)
  }, [start])

  const clearNotice = useCallback(() => setNotice(null), [])

  return { connecting: control.connecting, connect, notice, clearNotice }
}
