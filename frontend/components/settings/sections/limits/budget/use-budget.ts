'use client'

/**
 * PRD-307 §10.1 — the card's read of the workspace's spending limit, kept per workspace, and its save. The save
 * runs through `useStepUp`, so a refusal that wants a fresh sign-in asks the person to confirm it's them and sends
 * the limits once more.
 */
import { useCallback } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'

import { useWorkspace } from '@/components/workspace-provider'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { StepUpFailedError, isStepUpCancelled, themeErrorMessage, useStepUp } from '@/lib/theme-host/api'
import { readBudget, saveBudget } from './budget-api'
import type { BudgetChange, WorkspaceBudget } from './budget-api'
import { BUDGET_FAILED_DETAIL } from './copy'

const CLIENT_ERROR_MIN = 400
const SERVER_ERROR_MIN = 500

export function budgetKey(workspaceId: string | undefined): readonly unknown[] {
  return ['settings', 'limits', 'workspace-budget', workspaceId]
}

/** The refusals written for the person: a 4xx, or a confirmation that was closed or did not pass. */
function isForThePerson(error: unknown): boolean {
  if (isStepUpCancelled(error) || error instanceof StepUpFailedError) return true
  const status = typeof error === 'object' && error !== null ? (error as { status?: unknown }).status : undefined
  return typeof status === 'number' && status >= CLIENT_ERROR_MIN && status < SERVER_ERROR_MIN
}

export interface Budget {
  readonly read: SectionRead
  /** Undefined until read. */
  readonly budget: WorkspaceBudget | undefined
  /** Saves the limits; rejects with a `DraftRefusal` when the refusal was written for the person. */
  save(change: BudgetChange): Promise<void>
}

export function useBudget(): Budget {
  const { workspace } = useWorkspace()
  const client = useQueryClient()
  const put = useStepUp(saveBudget)
  const workspaceId = workspace?.id
  const query = useQuery({ queryKey: budgetKey(workspaceId), queryFn: readBudget, staleTime: 0 })
  const save = useCallback(async (change: BudgetChange) => {
    try {
      client.setQueryData(budgetKey(workspaceId), await put(change))
    } catch (error) {
      throw isForThePerson(error) ? new DraftRefusal(themeErrorMessage(error)) : error
    }
  }, [client, put, workspaceId])
  return { read: sectionReadOf([query], BUDGET_FAILED_DETAIL), budget: query.data, save }
}
