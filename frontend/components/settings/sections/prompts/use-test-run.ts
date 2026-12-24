'use client'

/**
 * PRD-294 §4.5 (US-207) — one test run, read again every `RUN_POLL_MS` while it is queued or running. Reading
 * stops when the run is done or failed, when the screen that shows it goes away, and when another prompt or run
 * is opened (the effect's own clean-up). When a run that was under way ends, the prompt's versions, record and
 * runs are read again, so Make live sees the new result.
 *
 * A read that fails while the run is followed does not end the following: it is tried again, every
 * `RUN_POLL_MS`, up to `RUN_POLL_RETRIES` times in a row; then reading stops and `stalled` says so, the last
 * answer still shown, and `retry` starts following again.
 */
import { useEffect, useRef, useState } from 'react'

import { getTestRun, type PromptTestRun } from '@/lib/api/system-prompts'

import { NOT_FOUND_STATUS, RUN_POLL_MS, RUN_POLL_RETRIES, UNPROCESSABLE_STATUS, isRunActive, statusOf } from './prompt-model'
import { useRefreshPrompt } from './prompt-queries'

export type RunRead =
  | { readonly kind: 'none' }
  | { readonly kind: 'loading' }
  | { readonly kind: 'ready'; readonly run: PromptTestRun }
  | { readonly kind: 'missing' }
  | { readonly kind: 'failed' }

export interface TestRunState {
  readonly read: RunRead
  /** Following a run under way stopped after reads failed `RUN_POLL_RETRIES` times in a row. */
  readonly stalled: boolean
  retry(): void
}

/** No such run on this prompt (404), or an address whose run id is not one at all (422). */
const MISSING_STATUSES: ReadonlySet<number> = new Set([NOT_FOUND_STATUS, UNPROCESSABLE_STATUS])

const NONE: RunRead = { kind: 'none' }
const LOADING: RunRead = { kind: 'loading' }

interface FollowCalls {
  readonly onRead: (read: RunRead) => void
  readonly onStalled: () => void
  readonly onEnded: () => void
}

/**
 * Reads the run until it ends or `stop` is called; returns `stop`. `known`: this run's answer already on the screen
 * (a Retry after following stalled), so a failed read is tried again rather than replacing it, and a run that ended
 * since then counts as ended.
 */
function followRun(promptId: string, runId: string, known: PromptTestRun | null, calls: FollowCalls): () => void {
  let stopped = false
  let sawActive = known !== null && isRunActive(known.state)
  let shown = known !== null
  let misses = 0
  let timer: ReturnType<typeof setTimeout> | undefined
  const again = () => { timer = setTimeout(() => { void tick() }, RUN_POLL_MS) }
  const failed = (error: unknown) => {
    const missing = MISSING_STATUSES.has(statusOf(error) ?? 0)
    if (!shown || missing) calls.onRead({ kind: missing ? 'missing' : 'failed' })
    else if (misses < RUN_POLL_RETRIES) { misses += 1; again() }
    else calls.onStalled()
  }
  const tick = async () => {
    try {
      const run = await getTestRun(promptId, runId)
      if (stopped) return
      shown = true
      misses = 0
      calls.onRead({ kind: 'ready', run })
      if (isRunActive(run.state)) { sawActive = true; again() } else if (sawActive) calls.onEnded()
    } catch (error) {
      if (!stopped) failed(error)
    }
  }
  void tick()
  return () => {
    stopped = true
    if (timer !== undefined) clearTimeout(timer)
  }
}

export function useTestRun(promptId: string | null, runId: string | null): TestRunState {
  const [read, setRead] = useState<RunRead>(promptId && runId ? LOADING : NONE)
  const [stalled, setStalled] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const refresh = useRefreshPrompt(promptId ?? '')
  const refreshRef = useRef(refresh)
  refreshRef.current = refresh
  const readRef = useRef(read)
  readRef.current = read

  useEffect(() => {
    setStalled(false)
    if (!promptId || !runId) {
      setRead(NONE)
      return undefined
    }
    const previous = readRef.current
    const known = previous.kind === 'ready' && previous.run.id === runId ? previous.run : null
    if (!known) setRead(LOADING)
    return followRun(promptId, runId, known, {
      onRead: setRead,
      onStalled: () => setStalled(true),
      onEnded: () => { void refreshRef.current() },
    })
  }, [promptId, runId, attempt])

  return { read, stalled, retry: () => setAttempt((count) => count + 1) }
}
