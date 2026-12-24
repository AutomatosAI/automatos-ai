'use client'

import { useQuery, useQueryClient } from '@tanstack/react-query'

import { playbookKeys } from '@/hooks/use-playbook-api'
import { apiClient } from '@/lib/api-client'
import type { PlaybookStepResult } from './playbook-step-progress'

/** One run, as `GET /api/workflow-recipes/{recipe}/executions/{execution}` answers it: the fields its page reads. */
export interface PlaybookRun {
  readonly recipe_name?: string | null
  readonly status: string
  readonly current_step?: number
  readonly total_steps?: number
  readonly step_results?: PlaybookStepResult[]
  readonly output_data?: { readonly final_output?: string; readonly total_duration_ms?: number } | null
  readonly error_message?: string | null
}

const POLL_MS = 3_000
/** How often the run is asked for once it could not be read a few times in a row. */
const SLOW_POLL_MS = 15_000
/** How many reads in a row must fail before the page says so. */
const FAILURES_TO_SAY_SO = 3

const FINISHED: ReadonlySet<string> = new Set(['completed', 'failed', 'cancelled'])
/** The run is not there, or not this person's to read: asking again cannot help. */
const MISSING_STATUSES: ReadonlySet<unknown> = new Set([403, 404])

const isFinished = (run: PlaybookRun | undefined) => run !== undefined && FINISHED.has(run.status)
const isMissing = (error: unknown) => MISSING_STATUSES.has((error as { status?: unknown } | null)?.status)

interface ReadState {
  readonly state: { readonly data: PlaybookRun | undefined; readonly error: unknown }
}

/** Whether the run may still change: it is neither finished nor missing. */
function mayChange({ state }: ReadState): boolean {
  return !isFinished(state.data) && !isMissing(state.error)
}

export interface PlaybookRunRead {
  readonly run: PlaybookRun | undefined
  /** The run may still change. True until the first answer, when nothing is known yet. */
  readonly isRunning: boolean
  /** There is no such run for this person. */
  readonly missing: boolean
  /** The last few reads all failed; the page keeps trying, less often. */
  readonly unreadable: boolean
  readonly cancel: () => Promise<void>
}

/**
 * One Playbook run, read again every few seconds until it finishes. React Query stops asking while the tab is hidden
 * and asks at once when the person comes back. A failed read is tried again, less often after a few in a row; a run
 * that is not there is not asked for again.
 */
export function usePlaybookRun(playbookId: string, executionId: string): PlaybookRunRead {
  const queryClient = useQueryClient()
  const queryKey = playbookKeys.execution(playbookId, executionId)
  const { data: run, error, failureCount } = useQuery({
    queryKey,
    queryFn: () => apiClient.getRecipeExecution(playbookId, executionId) as Promise<PlaybookRun>,
    staleTime: 0,
    retry: (_failures, reason) => !isMissing(reason),
    retryDelay: (failuresBefore) => (failuresBefore + 1 < FAILURES_TO_SAY_SO ? POLL_MS : SLOW_POLL_MS),
    refetchInterval: (_run, query) => (mayChange(query) ? POLL_MS : false),
    refetchOnWindowFocus: mayChange,
    refetchOnReconnect: mayChange,
  })

  const cancel = async () => {
    await apiClient.cancelRecipeExecution(playbookId, executionId)
    queryClient.setQueryData<PlaybookRun>(queryKey, (prev) => (prev ? { ...prev, status: 'cancelled' } : prev))
    // The server has the last word: the run may have finished just before it was cancelled.
    void queryClient.invalidateQueries({ queryKey })
  }

  return {
    run,
    isRunning: !isFinished(run),
    missing: isMissing(error),
    unreadable: failureCount >= FAILURES_TO_SAY_SO,
    cancel,
  }
}
