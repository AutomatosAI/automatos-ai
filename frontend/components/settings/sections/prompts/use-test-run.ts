'use client'

/**
 * PRD-294 §4.5 (US-207) — one test run, read again every `RUN_POLL_MS` while it is queued or running. Reading
 * stops when the run is done or failed, when the screen that shows it goes away, and when another prompt or run
 * is opened (the effect's own clean-up). When a run that was under way ends, the prompt's versions, record and
 * runs are read again, so Make live sees the new result.
 */
import { useEffect, useRef, useState } from 'react'

import { getTestRun, type PromptTestRun } from '@/lib/api/system-prompts'

import { NOT_FOUND_STATUS, RUN_POLL_MS, UNPROCESSABLE_STATUS, isRunActive, statusOf } from './prompt-model'
import { useRefreshPrompt } from './prompt-queries'

export type RunRead =
  | { readonly kind: 'none' }
  | { readonly kind: 'loading' }
  | { readonly kind: 'ready'; readonly run: PromptTestRun }
  | { readonly kind: 'missing' }
  | { readonly kind: 'failed' }

export interface TestRunState {
  readonly read: RunRead
  retry(): void
}

/** No such run on this prompt (404), or an address whose run id is not one at all (422). */
const MISSING_STATUSES: ReadonlySet<number> = new Set([NOT_FOUND_STATUS, UNPROCESSABLE_STATUS])

const NONE: RunRead = { kind: 'none' }
const LOADING: RunRead = { kind: 'loading' }

export function useTestRun(promptId: string | null, runId: string | null): TestRunState {
  const [read, setRead] = useState<RunRead>(promptId && runId ? LOADING : NONE)
  const [attempt, setAttempt] = useState(0)
  const refresh = useRefreshPrompt(promptId ?? '')
  const refreshRef = useRef(refresh)
  refreshRef.current = refresh

  useEffect(() => {
    if (!promptId || !runId) {
      setRead(NONE)
      return undefined
    }
    let stopped = false
    let sawActive = false
    let timer: ReturnType<typeof setTimeout> | undefined
    const tick = async () => {
      try {
        const run = await getTestRun(promptId, runId)
        if (stopped) return
        setRead({ kind: 'ready', run })
        if (isRunActive(run.state)) {
          sawActive = true
          timer = setTimeout(() => { void tick() }, RUN_POLL_MS)
        } else if (sawActive) {
          void refreshRef.current()
        }
      } catch (error) {
        if (!stopped) setRead({ kind: MISSING_STATUSES.has(statusOf(error) ?? 0) ? 'missing' : 'failed' })
      }
    }
    setRead(LOADING)
    void tick()
    return () => {
      stopped = true
      if (timer !== undefined) clearTimeout(timer)
    }
  }, [promptId, runId, attempt])

  return { read, retry: () => setAttempt((count) => count + 1) }
}
