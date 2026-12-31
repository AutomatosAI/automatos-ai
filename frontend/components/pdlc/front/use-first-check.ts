'use client'

import { useCallback, useEffect, useRef, useState } from 'react'

import { runPdlcBaseline } from '@/lib/api/pdlc'
import { errorText, type ErrorText } from '@/lib/error-text'

const MAX_POLLS = 120
const DEFAULT_POLL_MS = 2000

/** The check that is running: the server continues this one, and never starts it twice. */
export interface CheckRun {
  readonly runId: string
  readonly commit?: string
}

export interface FirstCheck {
  readonly running: boolean
  readonly error: ErrorText | null
  /** Started, not finished, and no longer watched: it can be looked at again. */
  readonly left: CheckRun | null
  readonly finished: boolean
  /** Starts one on the latest version, or on `commit`; with `run`, watches that one. */
  readonly start: (options?: { commit?: string; run?: CheckRun }) => Promise<void>
}

/** Runs an app's check of its own main version and watches it to the end. `onDone` then reads the page's data again. */
export function useFirstCheck(appId: string, onDone: () => void, pollMs: number = DEFAULT_POLL_MS): FirstCheck {
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<ErrorText | null>(null)
  const [left, setLeft] = useState<CheckRun | null>(null)
  const [finished, setFinished] = useState(false)
  const generation = useRef(0)
  const done = useRef(onDone)
  done.current = onDone

  useEffect(() => () => {
    generation.current += 1
  }, [appId])

  const start = useCallback(async ({ commit, run }: { commit?: string; run?: CheckRun } = {}) => {
    const mine = ++generation.current
    const current = () => mine === generation.current
    setRunning(true)
    setError(null)
    setFinished(false)
    let watched: CheckRun | undefined = run
    try {
      for (let asked = 0; asked < MAX_POLLS; asked += 1) {
        const at: string | undefined = watched?.commit ?? commit
        const answer = await runPdlcBaseline(appId, { ...(at ? { commit: at } : {}), ...(watched ? { run_id: watched.runId } : {}) })
        if (!current()) return
        watched = { runId: answer.run_id, commit: answer.commit ?? at }
        setLeft(watched)
        if (answer.status === 'completed') {
          setLeft(null)
          setFinished(true)
          done.current()
          return
        }
        await new Promise((resolve) => setTimeout(resolve, pollMs))
        if (!current()) return
      }
    } catch (err) {
      if (current()) setError(errorText(err, watched ? 'We lost sight of the check.' : 'The check did not start.'))
    } finally {
      if (current()) setRunning(false)
    }
  }, [appId, pollMs])

  return { running, error, left, finished, start }
}
