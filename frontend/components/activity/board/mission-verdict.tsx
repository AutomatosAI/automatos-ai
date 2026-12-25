'use client'

/**
 * PRD-252 D6 — a mission's card in Review is the mission's plan waiting for the
 * owner. Its buttons are the mission's own: Approve starts the mission through
 * the mission's approve endpoint (a ticket approval stranded it), and Reject
 * cancels it through the mission's reject endpoint. Changing the plan instead
 * happens on the mission's page. A step in Review is its mission's to check.
 * F291: Approve takes a note, which every step of the mission is given.
 *
 * PRD-315 7.3: the buttons say Approve and Reject; the line above them says what each does to the mission.
 */

import { useId, useState } from 'react'
import Link from 'next/link'
import { useQueryClient } from '@tanstack/react-query'
import { CheckCircle2, XCircle } from 'lucide-react'
import { toast } from 'sonner'
import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Button } from '@/components/ui/button'
import { boardQueryKeys } from '@/hooks/use-board-tasks'
import { useApproveMission, useRejectMission } from '@/hooks/use-missions-api'
import { APPROVE, REJECT } from '@/lib/governance/approval-words'
import { missionHref } from '@/lib/ticket-links'
import type { BoardTask } from '@/types/board'
import { APPROVE_WAITS, awaitsResult } from './awaited-result'

const MISSION_PLAN = 'mission_plan'
const VERDICT_BUTTON = `flex-1 ${TOUCH_TARGET}`

function failure(err: unknown, fallback: string): string {
  return err instanceof Error && err.message ? err.message : fallback
}

export function MissionVerdict({ task, onDecided }: { task: BoardTask; onDecided: () => void }) {
  const missionId = task.mission_id
  if (!missionId) return null
  if (task.review_reason !== MISSION_PLAN) {
    return (
      <Link href={missionHref(missionId) as any} className="text-sm text-primary underline-offset-2 hover:underline" data-testid="review-on-mission">
        Open the mission →
      </Link>
    )
  }
  return <MissionPlanVerdict missionId={missionId} unseen={awaitsResult(task)} onDecided={onDecided} />
}

interface MissionPlanVerdictProps {
  readonly missionId: string
  /** The ticket has a result that is not on screen (yet). */
  readonly unseen: boolean
  readonly onDecided: () => void
}

function MissionPlanVerdict({ missionId, unseen, onDecided }: MissionPlanVerdictProps) {
  const [rejecting, setRejecting] = useState(false)
  const [reason, setReason] = useState('')
  const [note, setNote] = useState('')
  const effectId = useId()
  const approve = useApproveMission()
  const reject = useRejectMission()
  const queryClient = useQueryClient()
  const busy = approve.isLoading || reject.isLoading
  const why = reason.trim()

  const decided = (message: string) => {
    toast.success(message)
    void queryClient.invalidateQueries({ queryKey: boardQueryKeys.all })
    onDecided()
  }
  const approveNow = () =>
    approve.mutate({ id: missionId, body: note.trim() ? { note: note.trim() } : {} }, {
      onSuccess: () => decided('Plan approved. The mission is starting.'),
      onError: (err) => toast.error(failure(err, 'Could not approve the plan')),
    })
  const rejectNow = () =>
    reject.mutate({ id: missionId, body: { reason: why } }, {
      onSuccess: () => decided('Plan rejected. The mission is cancelled.'),
      onError: (err) => toast.error(failure(err, 'Could not reject the plan')),
    })

  return (
    <div className="space-y-3" data-testid="mission-verdict">
      <p id={effectId} className="text-xs text-muted-foreground">
        This is the mission&apos;s plan. Approve starts the mission; Reject cancels it. To change the plan instead,{' '}
        <Link href={missionHref(missionId) as any} className="text-primary underline-offset-2 hover:underline" data-testid="review-on-mission">
          open the mission
        </Link>
        .{unseen && ` ${APPROVE_WAITS}`}
      </p>
      {rejecting && (
        <label className="block space-y-1.5">
          <span className="text-xs font-medium">Why reject the plan? Rejecting it cancels the mission.</span>
          <textarea
            autoFocus
            value={reason}
            disabled={busy}
            onChange={(e) => setReason(e.target.value)}
            rows={2}
            className="max-h-[30vh] w-full resize-y rounded border border-border bg-background px-2 py-1.5 text-sm outline-none focus:border-primary"
          />
        </label>
      )}
      {!rejecting && (
        <label className="block space-y-1.5">
          <span className="text-xs font-medium">A note for every step (optional)</span>
          <textarea
            value={note}
            disabled={busy}
            onChange={(e) => setNote(e.target.value)}
            rows={2}
            data-testid="plan-note"
            className="max-h-[30vh] w-full resize-y rounded border border-border bg-background px-2 py-1.5 text-sm outline-none focus:border-primary"
          />
        </label>
      )}
      <div className="flex gap-3">
        <Button variant="outline" className={VERDICT_BUTTON} disabled={busy} onClick={() => setRejecting((open) => !open)} aria-describedby={effectId}>
          {rejecting ? 'Keep the plan' : <><XCircle className="w-4 h-4 mr-2" /> {REJECT}</>}
        </Button>
        {rejecting ? (
          <Button variant="destructive" className={VERDICT_BUTTON} disabled={busy || !why} onClick={rejectNow} aria-describedby={effectId}>
            <XCircle className="w-4 h-4 mr-2" /> {REJECT}
          </Button>
        ) : (
          <Button className={VERDICT_BUTTON} disabled={busy || unseen} onClick={approveNow} aria-describedby={effectId}>
            <CheckCircle2 className="w-4 h-4 mr-2" /> {APPROVE}
          </Button>
        )}
      </div>
    </div>
  )
}
