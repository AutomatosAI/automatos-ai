'use client'

/**
 * A Mission parked at awaiting_approval, in the same Pending list as the approvals (PRD-200 S3).
 *
 * The mission list is composed client-side (Q4: no new route); the run row carries no dollar field, so the
 * coordinator stamps the priced cost into config at park time. PRD-315 7.1: it leads with the Mission's goal and says
 * what each answer does.
 */
import { useId, useState } from 'react'
import { Check, Pencil, X } from 'lucide-react'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import { useApproveMission, useRejectMission, useUpdateMissionPlan } from '@/hooks/use-missions-api'
import { APPROVE, REJECT } from '@/lib/governance/approval-words'
import type { MissionResponse } from '@/types/missions'
import { CARD_ACTION_BUTTON, CARD_ACTION_ICON, CardActions } from '../card-actions'
import { useCanAct } from '../use-can-act'
import { whenLabel } from './grant-words'
import { StatusChip } from './status-chip'

interface PlanTask {
  sequence_number?: number
  title?: string
  agent_role?: string
}

function missionCostLabel(mission: MissionResponse): string | null {
  const cfg = (mission.config ?? {}) as Record<string, unknown>
  const dollars = cfg.approval_estimated_cost_usd
  if (typeof dollars === 'number') return `est. $${dollars.toFixed(2)}`
  if (typeof mission.token_budget_estimate === 'number') {
    return `~${mission.token_budget_estimate.toLocaleString()} tokens`
  }
  return null
}

function planTasks(mission: MissionResponse): PlanTask[] {
  const tasks = (mission.plan as { tasks?: unknown } | null)?.tasks
  return Array.isArray(tasks) ? (tasks as PlanTask[]) : []
}

/**
 * Approve / Edit / Reject call the existing mission APIs; Edit reveals the plan
 * tasks with inline agent reassignment (PATCH /plan), the same affordance the
 * in-chat MissionApprovalWidget uses.
 */
export function MissionApprovalCard({ mission }: { mission: MissionResponse }) {
  const approve = useApproveMission()
  const reject = useRejectMission()
  const updatePlan = useUpdateMissionPlan()
  const canAct = useCanAct()  // PRD-292 §4.10: a viewer reads the plan; Approve, Edit and Reject are not drawn
  const leadId = useId()
  const [editing, setEditing] = useState(false)
  const busy = approve.isLoading || reject.isLoading || updatePlan.isLoading

  const cost = missionCostLabel(mission)
  const tasks = planTasks(mission)

  const handleApprove = async () => {
    try {
      await approve.mutateAsync({ id: mission.id, body: {} })
      toast.success('Mission approved. Its first steps are starting.')
    } catch {
      toast.error('Could not approve the Mission')
    }
  }

  const handleReject = async () => {
    try {
      await reject.mutateAsync({ id: mission.id, body: { reason: 'Rejected from approvals inbox' } })
      toast.info('Mission rejected')
    } catch {
      toast.error('Could not reject the Mission')
    }
  }

  // PRD-163 S4/Q57: reassign a task's agent before approval — the edit PATCHes
  // the plan so the change persists onto the task row the dispatcher executes.
  const commitRole = async (seq: number, value: string, original: string) => {
    const next = value.trim()
    if (!next || next === original.trim()) return
    try {
      await updatePlan.mutateAsync({
        id: mission.id,
        body: { task_edits: [{ sequence_number: seq, agent_role: next }] },
      })
      toast.success(`Task ${seq} reassigned to ${next}`)
    } catch {
      toast.error('Failed to update the plan')
    }
  }

  return (
    <div className="flex flex-col gap-2 rounded border border-border bg-background/50 p-3">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <p id={leadId} className="line-clamp-2 break-words text-sm font-medium">
            {mission.goal || 'Mission'}
            <span className="text-xs text-muted-foreground"> · Mission</span>
          </p>
          <p className="text-xs text-muted-foreground mt-0.5">
            Requested {whenLabel(mission.created_at)}
            {cost && <> · {cost}</>}
          </p>
        </div>
        <StatusChip status="pending">Waiting</StatusChip>
      </div>

      {editing && tasks.length > 0 && (
        <ol className="space-y-1 max-h-48 overflow-y-auto" aria-label="Plan tasks">
          {tasks.map((t, i) => {
            const seq = t.sequence_number ?? i + 1
            const role = t.agent_role || ''
            return (
              <li key={i} className="flex items-center gap-2 text-sm">
                <span className="w-5 shrink-0 text-xs text-muted-foreground">{seq}.</span>
                <span className="flex-1 truncate">{t.title}</span>
                <input
                  type="text"
                  aria-label={`Agent for task ${seq}`}
                  defaultValue={role}
                  disabled={busy}
                  placeholder="agent"
                  onBlur={(e) => commitRole(seq, e.target.value, role)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') (e.target as HTMLInputElement).blur()
                  }}
                  className="w-24 shrink-0 rounded border border-border bg-background px-1.5 py-0.5 text-[10px] text-muted-foreground outline-none focus:border-primary focus:text-foreground disabled:opacity-50"
                />
              </li>
            )
          })}
        </ol>
      )}

      <p className="text-xs text-muted-foreground">Approve starts the Mission. Reject cancels it.</p>

      {canAct && <CardActions>
        <Button size="sm" variant="outline" disabled={busy} onClick={handleReject} aria-describedby={leadId} className={CARD_ACTION_BUTTON}>
          <X className={CARD_ACTION_ICON} /> {REJECT}
        </Button>
        <Button size="sm" variant="outline" disabled={busy} onClick={() => setEditing((v) => !v)} className={CARD_ACTION_BUTTON}>
          <Pencil className={CARD_ACTION_ICON} /> Edit
        </Button>
        <Button size="sm" disabled={busy} onClick={handleApprove} aria-describedby={leadId} className={CARD_ACTION_BUTTON}>
          <Check className={CARD_ACTION_ICON} /> {APPROVE}
        </Button>
      </CardActions>}
    </div>
  )
}
