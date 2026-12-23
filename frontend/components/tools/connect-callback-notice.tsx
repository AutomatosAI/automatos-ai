'use client'

/**
 * PRD-318 US-201.2 — when a blocked popup sent the whole tab to the sign-in, `/tools/callback`
 * returns here with `?connect_result=connected|unsettled` or `?error=connection_failed` and
 * `?connect_app=<APP>`. Announce the outcome by the app's name, refresh the workspace's apps,
 * and tidy those query parameters from the address bar.
 */
import { useEffect, useRef } from 'react'
import { useSearchParams } from 'next/navigation'
import { useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import type { AppView } from './app-view'
import { handleComposioConnectedMessage } from './composio-connection-message'
import { SIGN_IN_NOT_SETTLED, notSettledMessage } from './copy'

interface ConnectCallbackNoticeProps {
  readonly find: (name: string) => AppView | undefined
  readonly ready: boolean
}

function appDisplayName(raw: string | null | undefined, find: (name: string) => AppView | undefined): string {
  const cleaned = (raw ?? '').trim()
  if (!cleaned) return 'App'
  const known = find(cleaned)
  if (known?.displayName) return known.displayName
  const words = cleaned.replace(/[_-]+/g, ' ').toLowerCase()
  return words.charAt(0).toUpperCase() + words.slice(1)
}

export function ConnectCallbackNotice({ find, ready }: ConnectCallbackNoticeProps) {
  const params = useSearchParams()
  const queryClient = useQueryClient()
  const handled = useRef<string | null>(null)

  const result = params?.get('connect_result')
  const error = params?.get('error')
  const appParam = params?.get('connect_app')
  const key = result || error === 'connection_failed' ? `${result ?? ''}|${error ?? ''}|${appParam ?? ''}` : null

  useEffect(() => {
    if (!key || !ready || handled.current === key) return
    handled.current = key
    const label = appDisplayName(appParam, find)

    if (error === 'connection_failed' || result === 'ended') {
      void handleComposioConnectedMessage({ app: label, connected: false }, { queryClient, toast })
    } else if (result === 'connected') {
      void handleComposioConnectedMessage({ app: label, connected: true }, { queryClient, toast })
    } else if (result === 'unsettled') {
      void queryClient.invalidateQueries({ queryKey: ['tools'] })
      void queryClient.invalidateQueries({ queryKey: ['composio', 'connections'] })
      toast(SIGN_IN_NOT_SETTLED, { description: notSettledMessage(label) })
    }

    const next = new URLSearchParams(params?.toString() ?? '')
    next.delete('connect_result')
    next.delete('connect_app')
    if (error === 'connection_failed') next.delete('error')
    const qs = next.toString()
    const base = window.location.pathname || '/tools'
    const nextUrl = `${qs ? `${base}?${qs}` : base}${window.location.hash}`
    window.history.replaceState(window.history.state, '', nextUrl)
  }, [key, ready, appParam, error, result, find, params, queryClient])

  return null
}
