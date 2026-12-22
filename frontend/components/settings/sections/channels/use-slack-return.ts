'use client'

/**
 * PRD-314: what the page Slack returns to does with its address. Cancel goes back to Channels, with nothing
 * sent. A `code` and `state` are sent once, when the workspace is known; connected opens the channel. When the
 * person closed the "confirm it's you" prompt, the same code can be sent again; any other refusal needs a new
 * start, because the server uses each state once.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'

import { useWorkspace } from '@/hooks/use-workspace'
import { StepUpFailedError, isStepUpCancelled, themeErrorMessage, useStepUp } from '@/lib/theme-host/api'

import { INCOMPLETE_ANSWER, finishSlackConnect, slackCancelledHref, slackConnectedHref } from './slack-connect'

const CANCELLED_BY_THE_PERSON = 'access_denied'

export type SlackReturn =
  | { readonly phase: 'working' }
  | { readonly phase: 'failed'; readonly message: string; readonly canResend: boolean }

const WORKING: SlackReturn = { phase: 'working' }

export function useSlackReturn(): { readonly result: SlackReturn; readonly resend: () => void } {
  const params = useSearchParams()
  const router = useRouter()
  const { loading } = useWorkspace()
  const finish = useStepUp(finishSlackConnect)
  const [result, setResult] = useState<SlackReturn>(WORKING)
  const handled = useRef(false)

  const error = params?.get('error') ?? null
  const code = params?.get('code') ?? null
  const state = params?.get('state') ?? null

  const send = useCallback(async () => {
    if (!code || !state) {
      setResult({ phase: 'failed', message: INCOMPLETE_ANSWER, canResend: false })
      return
    }
    setResult(WORKING)
    try {
      const connected = await finish(code, state)
      router.replace(slackConnectedHref(connected.id))
    } catch (refused) {
      const canResend = isStepUpCancelled(refused) || refused instanceof StepUpFailedError
      setResult({ phase: 'failed', message: themeErrorMessage(refused), canResend })
    }
  }, [code, state, finish, router])

  useEffect(() => {
    if (loading || handled.current) return
    handled.current = true
    if (error === CANCELLED_BY_THE_PERSON) {
      router.replace(slackCancelledHref())
      return
    }
    if (error) {
      setResult({ phase: 'failed', message: INCOMPLETE_ANSWER, canResend: false })
      return
    }
    void send()
  }, [loading, error, router, send])

  return { result, resend: () => { void send() } }
}
