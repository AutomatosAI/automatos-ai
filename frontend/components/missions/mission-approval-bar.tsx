'use client'

/**
 * The bar a Mission waits under until a person approves or rejects its plan:
 * what the plan would cost, how many steps may run at once, the budget, and
 * whether each step is checked first. That switch sat above the page's own
 * title (PRD-315 4.15); here it is read just before Approve. Moved out of
 * mission-detail-page.tsx, which was at its size limit.
 */

import { useState } from 'react'
import { Check, Eye, XCircle } from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Textarea } from '@/components/ui/textarea'
import { useApproveMission, useRejectMission } from '@/hooks/use-missions-api'
import { APPROVE, REJECT } from '@/lib/governance/approval-words'
import type { MissionDetailResponse } from '@/types/missions'
import { approveBody, BUDGET_MIN_TOKENS } from './approve-body'
import { MissionStepCheckToggle } from './mission-step-check-toggle'

const PARALLEL_CHOICES = ['1', '2', '3'] as const
/** As a Mission's ticket says it (activity/board/mission-verdict.tsx). */
const KEEP = 'Keep the plan'

interface MissionApprovalBarProps {
  missionId: string
  mission: MissionDetailResponse
}

/**
 * Drawn for every Mission and empty unless its plan waits for a person: both requests live here, so an answer that
 * comes back after the Mission has moved on still says what happened.
 */
export function MissionApprovalBar({ missionId, mission }: MissionApprovalBarProps) {
  const approve = useApproveMission()
  const reject = useRejectMission()
  const [rejecting, setRejecting] = useState(false)
  const [reason, setReason] = useState('')

  if (mission.state !== 'awaiting_approval') return null

  const rejectPlan = () =>
    reject.mutate(
      { id: missionId, body: { reason: reason.trim() } },
      {
        onSuccess: () => {
          toast.success('Plan rejected. The Mission is cancelled.')
          setReason('')
          setRejecting(false)
        },
        onError: (err) => toast.error(err.message),
      },
    )

  return (
    <section
      aria-label="Plan approval"
      className="space-y-3 border-b border-primary/30 bg-primary/5 px-4 py-3 md:px-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-3">
        <PlanFacts mission={mission} />
        <ApproveControls
          missionId={missionId}
          mission={mission}
          approve={approve}
          rejecting={rejecting}
          onReject={() => setRejecting((open) => !open)}
        />
      </div>
      <MissionStepCheckToggle missionId={missionId} />
      {rejecting && (
        <RejectNote reason={reason} onReason={setReason} sending={reject.isLoading} onSend={rejectPlan} />
      )}
    </section>
  )
}

/** What the plan holds: its complexity, its token estimate and the steps that run together. */
function PlanFacts({ mission }: { mission: MissionDetailResponse }) {
  const { complexity_tier: complexity, token_budget_estimate: tokens, parallel_groups: groups } = mission
  return (
    <div className="min-w-[240px] flex-1">
      <div className="flex items-center gap-2 text-sm text-primary">
        <Eye className="h-4 w-4 shrink-0" />
        <span>Review the plan below, then approve or reject. Rejecting it cancels the Mission.</span>
      </div>
      <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted-foreground">
        {complexity && (
          <span>Complexity: <span className="font-medium text-foreground">{complexity}</span></span>
        )}
        {tokens != null && tokens > 0 && (
          <span>Est. tokens: <span className="font-medium text-foreground">{tokens.toLocaleString()}</span></span>
        )}
        {Array.isArray(groups) && groups.length > 0 && (
          <span>Parallel groups: <span className="font-medium text-foreground">{groups.join(', ')}</span></span>
        )}
        {mission.has_synthesis_tasks && <span className="text-agent">Has synthesis tasks</span>}
      </div>
    </div>
  )
}

interface ApproveControlsProps extends MissionApprovalBarProps {
  approve: ReturnType<typeof useApproveMission>
  /** The reason box is open: the button that opened it closes it again. */
  rejecting: boolean
  onReject: () => void
}

/** How many steps may run at once and the budget (F165), then Reject and Approve. */
function ApproveControls({ missionId, mission, approve, rejecting, onReject }: ApproveControlsProps) {
  const [maxConcurrent, setMaxConcurrent] = useState<string | null>(null)
  // F165: the approve route takes a token budget; plan edits go to the plan route first.
  const [tokenBudget, setTokenBudget] = useState('')

  const send = () => {
    const { body, error } = approveBody(maxConcurrent, tokenBudget, mission.max_concurrent)
    if (error) {
      toast.error(error)
      return
    }
    approve.mutate(
      { id: missionId, body },
      {
        onSuccess: () => {
          toast.success('Plan approved. The Mission is running.')
          setMaxConcurrent(null)
          setTokenBudget('')
        },
        onError: (err) => toast.error(err.message),
      },
    )
  }

  return (
    <div className="flex flex-wrap items-center gap-2">
      <div className="flex items-center gap-1.5">
        <span className="whitespace-nowrap text-[11px] text-muted-foreground">Parallel:</span>
        <Select value={maxConcurrent ?? String(mission.max_concurrent)} onValueChange={setMaxConcurrent}>
          <SelectTrigger aria-label="Max concurrent steps" className="h-7 w-16 text-xs !rounded-md">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {PARALLEL_CHOICES.map((n) => (
              <SelectItem key={n} value={n}>{n}</SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      <div className="flex items-center gap-1.5">
        <span className="whitespace-nowrap text-[11px] text-muted-foreground">Budget:</span>
        <Input
          type="number"
          inputMode="numeric"
          min={BUDGET_MIN_TOKENS}
          step={BUDGET_MIN_TOKENS}
          placeholder={mission.token_budget_estimate != null ? String(mission.token_budget_estimate) : 'tokens'}
          value={tokenBudget}
          onChange={(e) => setTokenBudget(e.target.value)}
          className="h-7 w-28 text-xs"
          aria-label="Token budget for this mission"
        />
      </div>
      <Button
        variant="outline"
        size="sm"
        className="text-destructive border-destructive/30 hover:bg-destructive/10"
        onClick={onReject}
      >
        <XCircle className="w-3.5 h-3.5 mr-1.5" />
        {rejecting ? KEEP : REJECT}
      </Button>
      <Button
        size="sm"
        className="bg-success hover:bg-success/80 text-white"
        disabled={approve.isLoading}
        onClick={send}
      >
        <Check className="w-3.5 h-3.5 mr-1.5" />
        {APPROVE}
      </Button>
    </div>
  )
}

interface RejectNoteProps {
  reason: string
  onReason: (reason: string) => void
  sending: boolean
  onSend: () => void
}

/** Why the plan is rejected. The server cancels the Mission with it (`reject_plan`), and keeps the reason. */
function RejectNote({ reason, onReason, sending, onSend }: RejectNoteProps) {
  return (
    <div className="flex gap-2">
      <Textarea
        aria-label="Why reject the plan?"
        placeholder="Why reject the plan?"
        value={reason}
        onChange={(e) => onReason(e.target.value)}
        className="min-h-[60px] text-sm bg-background/50"
        rows={2}
      />
      <Button
        variant="destructive"
        size="sm"
        className="self-end"
        disabled={sending || !reason.trim()}
        onClick={onSend}
      >
        {REJECT}
      </Button>
    </div>
  )
}
