'use client'

/**
 * PRD-291 §4.3 — Run now: `POST /api/heartbeat/agents/{id}/run`; it runs on the saved settings. The route also
 * answers 200 for a run it skipped or that ended in an error, so the answer decides what the person is told.
 */
import { useCallback, useState } from 'react'
import { toast } from 'sonner'

import { apiClient } from '@/lib/api-client'
import { RUN_DONE, RUN_FAILED } from './heartbeat-copy'
import { runProblemOf } from './heartbeat-model'

export interface RunHeartbeat {
  readonly running: boolean
  /** What went wrong with the last run, in words; null when nothing did. */
  readonly problem: string | null
  run(): Promise<void>
}

/** `onRan` is called once the route answered: what ran is stored by then. */
export function useRunHeartbeat(agentId: number, onRan: () => void): RunHeartbeat {
  const [running, setRunning] = useState(false)
  const [problem, setProblem] = useState<string | null>(null)
  const run = useCallback(async () => {
    setRunning(true)
    setProblem(null)
    try {
      const found = runProblemOf(await apiClient.post<unknown>(`/api/heartbeat/agents/${agentId}/run`))
      setProblem(found)
      if (found) toast.error(found)
      else toast.success(RUN_DONE)
      onRan()
    } catch (error) {
      console.error('Failed to run heartbeat:', error)
      setProblem(RUN_FAILED)
      toast.error(RUN_FAILED)
    } finally {
      setRunning(false)
    }
  }, [agentId, onRan])
  return { running, problem, run }
}
