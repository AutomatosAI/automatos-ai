'use client'

/**
 * PRD-291 §4.2, D9 — changing the agent's status from the head. It saves at once, through today's status
 * call (the agent's update with `{ status }`), not through the page's Save, then reads the agent again.
 *
 * Before writing, it counts the agent's tickets in progress on the board. With none, the change is made at
 * once; with some, it asks once and says how many. When the board does not answer, it asks too, and says
 * the count is not known. A failure leaves the status as it was and says so.
 */
import { useCallback, useState } from 'react'

import { useUpdateAgentConfig } from '@/hooks/use-agent-api'
import { apiClient } from '@/lib/api-client'
import { refusalOf } from '@/components/shared/page/draft/draft-model'
import { statusNotChanged } from './head-actions-copy'
import { STORED_STATUS, inProgressCountOf, tasksInProgressPath } from './status-model'
import type { StatusChoice } from './status-model'

export type StatusStep =
  | { readonly kind: 'idle' }
  | { readonly kind: 'checking'; readonly choice: StatusChoice }
  /** Waiting for the person: `count` is null when the board did not answer. */
  | { readonly kind: 'asking'; readonly choice: StatusChoice; readonly count: number | null }
  | { readonly kind: 'saving'; readonly choice: StatusChoice }

const IDLE: StatusStep = { kind: 'idle' }

export interface StatusChange {
  readonly step: StatusStep
  /** The sentence of the last failed change; null after a change that worked. */
  readonly failure: string | null
  choose(choice: StatusChoice): void
  confirm(): void
  cancel(): void
}

async function readInProgressCount(agentId: number): Promise<number | null> {
  try {
    return inProgressCountOf(await apiClient.request<unknown>(tasksInProgressPath(agentId)))
  } catch (error) {
    console.error('[agent page] reading the tasks in progress failed', error)
    return null
  }
}

export function useStatusChange(agentId: number, current: StatusChoice, refetch: () => void): StatusChange {
  const update = useUpdateAgentConfig()
  const [step, setStep] = useState<StatusStep>(IDLE)
  const [failure, setFailure] = useState<string | null>(null)

  const write = useCallback(async (choice: StatusChoice) => {
    setStep({ kind: 'saving', choice })
    try {
      await update.mutateAsync({ agentId: String(agentId), config: { status: STORED_STATUS[choice] } })
      refetch()
    } catch (error) {
      console.error('[agent page] changing the status failed', error)
      setFailure(statusNotChanged(refusalOf(error)))
    } finally {
      setStep(IDLE)
    }
  }, [agentId, refetch, update])

  const choose = useCallback((choice: StatusChoice) => {
    if (step.kind !== 'idle' || choice === current) return
    setFailure(null)
    setStep({ kind: 'checking', choice })
    void readInProgressCount(agentId).then((count) => {
      if (count === 0) return write(choice)
      setStep({ kind: 'asking', choice, count })
      return undefined
    })
  }, [agentId, current, step.kind, write])

  const confirm = useCallback(() => {
    if (step.kind === 'asking') void write(step.choice)
  }, [step, write])

  const cancel = useCallback(() => setStep(IDLE), [])

  return { step, failure, choose, confirm, cancel }
}
