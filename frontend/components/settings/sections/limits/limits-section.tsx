'use client'

/**
 * PRD-307 §10.1, PRD-293 US-410, D27, D29 — Settings → Limits. Everyone in the workspace has its spending limit
 * here (./budget): owners and admins change it, others read it. The install's operator also has the install's
 * own limits, "For the whole install": the daily spend limit with today's spend bar and the two request limits,
 * which an operator changes whatever their role in the open workspace. Both save with the section's one Save.
 *
 * The install's reads are the operator's only, so nobody else's page makes them. For the operator a workspace
 * read that is out or failed shows in that card's place and leaves the install's card usable.
 */
import { useCallback } from 'react'

import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import { LoadFailedCard, SkeletonCard } from '@/components/shared/page/load-states'
import type { BulkUpdateRequest, SystemSetting } from '@/lib/api/system-settings'
import { BUDGET_AREA_ID, BudgetCard } from './budget/budget-card'
import { BUDGET_PART_LABEL } from './budget/copy'
import { useBudget } from './budget/use-budget'
import type { Budget } from './budget/use-budget'
import { FAILED_DETAIL, LIMITS_CARD_TITLE, LIMIT_SPECS } from './copy'
import { useInstallRows } from './install-rows'
import { LimitsCard, LIMITS_AREA_ID } from './limits-card'
import { LimitsSide } from './limits-side'
import { useDailySpend } from './use-daily-spend'

const BUDGET_AREA: DraftArea = { id: BUDGET_AREA_ID, label: BUDGET_PART_LABEL }
const WORKSPACE_AREAS: readonly DraftArea[] = [BUDGET_AREA]
const OPERATOR_AREAS: readonly DraftArea[] = [BUDGET_AREA, { id: LIMITS_AREA_ID, label: LIMITS_CARD_TITLE }]
const WORKSPACE_LOADING: LoadingCards = { main: 1, side: 0 }
const OPERATOR_LOADING: LoadingCards = { main: 2, side: 1 }

interface VariantProps {
  readonly budget: Budget
  readonly readOnly: boolean
}

/** The workspace's card, or its own loading shape or failed card, beside the install's. */
function BudgetSlot({ budget, readOnly }: VariantProps) {
  if (budget.budget) return <BudgetCard budget={budget.budget} readOnly={readOnly} onSave={budget.save} />
  if (budget.read.state === 'failed') {
    return <LoadFailedCard name={BUDGET_PART_LABEL} detail={budget.read.detail} onRetry={budget.read.retry} testId="budget-failed" />
  }
  return <SkeletonCard />
}

function useInstallLimits() {
  const installRows = useInstallRows('limits', LIMIT_SPECS, FAILED_DETAIL)
  const daily = useDailySpend()
  const { save, reset } = installRows
  const { refetch } = daily
  const saveRows = useCallback(async (updates: readonly BulkUpdateRequest[]) => {
    await save(updates)
    await refetch()
  }, [save, refetch])
  const resetRows = useCallback(async (rows: readonly SystemSetting[]) => {
    await reset(rows)
    await refetch()
  }, [reset, refetch])
  return { read: installRows.read, rows: installRows.rows, spend: daily.read, saveRows, resetRows }
}

function OperatorLimits({ budget, readOnly }: VariantProps) {
  const { read, rows, spend, saveRows, resetRows } = useInstallLimits()
  return (
    <SectionFrame
      section="limits" areas={OPERATOR_AREAS} readOnly={false} read={read} loadingCards={OPERATOR_LOADING}
      main={rows ? (
        <>
          <BudgetSlot budget={budget} readOnly={readOnly} />
          <LimitsCard rows={rows} spend={spend} onSave={saveRows} onReset={resetRows} />
        </>
      ) : null}
      side={rows ? <LimitsSide rows={rows} onReset={resetRows} /> : null}
    />
  )
}

function WorkspaceLimits({ budget, readOnly }: VariantProps) {
  return (
    <SectionFrame
      section="limits" areas={WORKSPACE_AREAS} readOnly={readOnly} read={budget.read} loadingCards={WORKSPACE_LOADING}
      main={<BudgetSlot budget={budget} readOnly={readOnly} />}
    />
  )
}

export function LimitsSection({ isOperator, readOnly }: SectionBodyProps) {
  const budget = useBudget()
  const Variant = isOperator ? OperatorLimits : WorkspaceLimits
  return <Variant budget={budget} readOnly={readOnly} />
}
