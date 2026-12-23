'use client'

/**
 * PRD-300 §5.4, §5.13 (US-217) — a change that waits for approval, on the open dashboard, in the bar's family:
 * - the manager who saved it: "Your change is waiting for another manager's approval.", its note and Compare;
 * - another manager the read says may approve it (`can_approve`): "A change to this dashboard is waiting for your
 *   approval.", the note with who saved it and when, Compare, Refuse and Approve. Approve and Refuse put the answer in
 *   the cache (Data's hook) and say the outcome; a refusal is said by the hook.
 * Anyone else sees no notice (the read gives no waiting version to anyone who is not a manager). A dashboard never
 * shown yet gets the same notices. There is no Withdraw: the server has no such act for a dashboard.
 */
import { Check, GitCompare } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { useDecideDashboardVersion } from '@/hooks/use-dashboard-edit'
import { timeAt } from '@/lib/dashboards/format'
import {
  APPROVE,
  APPROVED_OUTCOME,
  COMPARE,
  NOTE_PREFIX,
  REFUSE,
  REFUSED_OUTCOME,
  WAITING_BY_YOU,
  WAITING_FOR_YOU,
  waitingFacts,
} from '@/lib/dashboards/labels'
import type { DashboardAnswer, WaitingVersion } from '@/lib/dashboards/types'

import { BAR_BUTTON, BAR_ICON } from '../open/bar-button'

export interface WaitingNoticesProps {
  readonly answer: DashboardAnswer
  readonly onCompare: () => void
  /** Approved or refused: `sentence` is the outcome to say. */
  readonly onDecided: (sentence: string) => void
}

function CompareButton({ onCompare }: { onCompare: () => void }) {
  return (
    <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={onCompare}>
      <GitCompare aria-hidden className={BAR_ICON} />
      {COMPARE}
    </Button>
  )
}

function Decide({ dashboardId, waiting, onDecided }: { dashboardId: string; waiting: WaitingVersion; onDecided: (sentence: string) => void }) {
  const decide = useDecideDashboardVersion(dashboardId)
  const choose = (decision: 'approve' | 'refuse') =>
    decide.mutate(
      { versionId: waiting.version, decision },
      { onSuccess: () => onDecided(decision === 'approve' ? APPROVED_OUTCOME : REFUSED_OUTCOME) },
    )
  return (
    <>
      <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} disabled={decide.isLoading} onClick={() => choose('refuse')}>
        {REFUSE}
      </Button>
      <Button type="button" size="sm" className={BAR_BUTTON} disabled={decide.isLoading} onClick={() => choose('approve')}>
        <Check aria-hidden className={BAR_ICON} />
        {APPROVE}
      </Button>
    </>
  )
}

/** The line under the notice: the note for its author; the note, who saved it and when for the one who decides. */
function factsOf(waiting: WaitingVersion): string | null {
  if (!waiting.by_you) return waitingFacts(waiting.note, waiting.saved_by_name, timeAt(waiting.created_at, new Date()))
  return waiting.note === null ? null : `${NOTE_PREFIX}${waiting.note}`
}

export function WaitingNotices({ answer, onCompare, onDecided }: WaitingNoticesProps) {
  const waiting = answer.waiting
  if (waiting === null) return null
  const mine = waiting.by_you
  if (!mine && !answer.can_approve) return null
  const facts = factsOf(waiting)
  return (
    <section role="status" aria-label={mine ? WAITING_BY_YOU : WAITING_FOR_YOU}
      className="flex flex-wrap items-center gap-x-4 gap-y-2.5 rounded-xl border border-border bg-card px-4 py-3" data-testid="waiting-notice">
      <div className="min-w-0 flex-1">
        <p className="text-[13px] text-foreground">{mine ? WAITING_BY_YOU : WAITING_FOR_YOU}</p>
        {facts !== null && <p className="mt-0.5 text-[12px] text-muted-foreground">{facts}</p>}
      </div>
      <div className="ml-auto flex flex-wrap gap-2">
        <CompareButton onCompare={onCompare} />
        {!mine && <Decide dashboardId={answer.dashboard.id} waiting={waiting} onDecided={onDecided} />}
      </div>
    </section>
  )
}
