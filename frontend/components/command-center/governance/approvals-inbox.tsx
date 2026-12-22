'use client'

/**
 * ApprovalsInbox — PRD-196 S1 (P2-15, governance I.1).
 *
 * The front door for durable approval grants: pending grants first (subject,
 * tool, risk tier, Art.14 oversight rationale, estimated cost, requested/expires),
 * then the ones nobody waits for any more, folded (PRD-315 2.1, ./expired-approvals),
 * decided grants below with a status filter. Pending holds what a person can still act on,
 * so its number is the Command Center's for approvals. Grant / Deny call the API gated to
 * owners, admins and editors (PRD-266 D16; a member's or viewer's 403 says so plainly),
 * Revoke the ws-admin-gated one (PRD-196 S2); each refreshes on decision.
 *
 * Reuses the approval cards' oversight presentation (OversightNote: the tier
 * label + the Art.14 note) rather than forking a rival card.
 */

import { useMemo, useState } from 'react'
import Link from 'next/link'
import { Check, X, Ban, Clock, Pencil } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { toast } from 'sonner'
import { ReadAndSign } from '@/components/changes/read-and-sign'
import { OversightNote } from '@/components/widgets/oversight-note'
import { CardActions, CARD_ACTION_BUTTON, CARD_ACTION_ICON } from '../card-actions'
import {
  useApprovalGrants,
  useGrantApproval,
  useDenyApproval,
  useRevokeApproval,
} from '@/hooks/use-approval-grants'
import {
  useMissions,
  useApproveMission,
  useRejectMission,
  useUpdateMissionPlan,
} from '@/hooks/use-missions-api'
import { isChangeGrant } from '@/lib/changes/grant'
import { countShown, groupApprovals, isOpenQuestion, type ListedGrant } from '@/lib/governance/approval-groups'
import { ownerLine, ticketLabel } from '@/lib/grant-owner'
import { useCanAct } from '../use-can-act'
import { ExpiredApprovals } from './expired-approvals'
import { decisionFailedLine, decisionLine, grantAction, grantSubject, whenLabel } from './grant-words'
import { APPROVALS_REFUSAL_LINE, grantsLoadErrorLine } from '@/lib/grant-refusal'
import { executedOutcomeLine, executedResultOf, refusedClickLine } from '@/lib/grant-outcome'
import { QUESTIONS_HREF } from '@/lib/ticket-links'
import type { MissionResponse } from '@/types/missions'

const PENDING = 'pending'
const DECIDED_STATUSES = ['granted', 'denied', 'revoked', 'expired'] as const
const LOAD_ERROR = 'Could not load approvals.'
/** The most missions one read answers (`GET /api/missions`); its `total` counts them all. */
const MISSIONS_PER_READ = 100

function statusTone(status: string): string {
  switch (status) {
    case 'granted':
      return 'hsl(82 30% 33%)'
    case 'denied':
    case 'expired':
      return 'hsl(0 62% 38%)'
    case 'revoked':
      return 'hsl(38 78% 27%)'
    default:
      return 'hsl(213 51% 45%)'
  }
}

/**
 * One grant with its decision buttons; a ticket shows its own (PRD-252 R1, ticket-approvals.tsx). PRD-292 §4.7: it
 * names what it allows and its ticket by number and title, never `subject_type:id`; §4.10: a viewer reads it, and
 * Grant, Deny and Revoke are not drawn.
 */
export function GrantCard({ grant }: { grant: ListedGrant }) {
  const grantMut = useGrantApproval()
  const denyMut = useDenyApproval()
  const revokeMut = useRevokeApproval()
  const canAct = useCanAct()
  const busy = grantMut.isLoading || denyMut.isLoading || revokeMut.isLoading

  const act = async (
    mut: { mutateAsync: (id: number) => Promise<unknown> },
    decision: 'granted' | 'denied' | 'revoked',
  ) => {
    try {
      const res = await mut.mutateAsync(grant.id)
      // P256-FIX-N17-2 (F444): a yes whose call failed says so, never "granted".
      const executed = mut === grantMut ? executedResultOf(res) : undefined
      if (executed?.success === false) toast.error(executedOutcomeLine(executed))
      else toast.success(decisionLine(grant, decision))
    } catch (err) {
      // P256-FIX-N17-3 (F439): an expired or replaced card says so, in the server's words.
      toast.error(refusedClickLine(err, decisionFailedLine(grant, decision)))
    }
  }

  const oversight = grant.oversight
  const cost = grant.estimated_cost_usd
  // The owner line names the ticket when the server sent it; the subject names one it did not.
  const subject = ticketLabel(grant.owner) ? null : grantSubject(grant)

  return (
    <div className="flex flex-col gap-2 rounded border border-border bg-background/50 p-3">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="text-sm font-medium truncate">
            {grantAction(grant)}
            {subject && <span className="text-xs text-muted-foreground"> · {subject}</span>}
          </p>
          {ownerLine(grant.owner) && (
            <p className="text-xs text-muted-foreground mt-0.5 truncate">{ownerLine(grant.owner)}</p>
          )}
          <p className="text-xs text-muted-foreground mt-0.5">
            Requested {whenLabel(grant.requested_at)}
            {grant.expires_at && <> · {grant.stopped_waiting === 'expired' ? 'expired' : 'expires'} {whenLabel(grant.expires_at)}</>}
            {cost && <> · est. ${cost}</>}
          </p>
        </div>
        <span
          className="shrink-0 rounded px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide"
          style={{ color: statusTone(grant.status), border: `1px solid ${statusTone(grant.status)}` }}
        >
          {grant.status}
        </span>
      </div>

      {/* Art.14 oversight note — the approval cards' shared presentation */}
      {oversight && (
        <OversightNote tier={oversight.tier} riskClass={oversight.risk_class} rationale={oversight.rationale} />
      )}

      {/* PRD-256 FX-008: the card's own question (subject and change), as the chat card shows it. */}
      {grant.question_md ? (
        <p className="text-xs whitespace-pre-line break-words">{grant.question_md}</p>
      ) : grant.reason && <p className="text-xs text-muted-foreground">{grant.reason}</p>}

      {canAct && grant.status === PENDING && (
        <CardActions>
          <Button size="sm" variant="outline" disabled={busy} onClick={() => act(denyMut, 'denied')} className={CARD_ACTION_BUTTON}>
            <X className={CARD_ACTION_ICON} /> Deny
          </Button>
          {/* PRD-316: a change is approved by a signature over what it does, never by this click. */}
          {isChangeGrant(grant) ? <ReadAndSign changeId={grant.subject_id} reason={grant.reason} /> : (
            <Button size="sm" disabled={busy} onClick={() => act(grantMut, 'granted')} className={CARD_ACTION_BUTTON}>
              <Check className={CARD_ACTION_ICON} /> Grant
            </Button>
          )}
        </CardActions>
      )}
      {canAct && grant.status === 'granted' && (
        <CardActions>
          <Button size="sm" variant="outline" disabled={busy} onClick={() => act(revokeMut, 'revoked')} className={CARD_ACTION_BUTTON}>
            <Ban className={CARD_ACTION_ICON} /> Revoke
          </Button>
        </CardActions>
      )}
    </div>
  )
}

// PRD-200 S3: parked missions are a second pending plane. The mission list is
// composed client-side (Q4 — no new route); the run row carries no dollar field,
// so the coordinator stamps the priced cost into config at park time.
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
 * MissionApprovalCard — a mission parked at awaiting_approval, rendered in the
 * same Pending rail as durable grants (shared shell + palette, not a rival
 * card). Approve / Edit / Reject call the existing mission APIs; Edit reveals
 * the plan tasks with inline agent reassignment (PATCH /plan), the same
 * affordance the in-chat MissionApprovalWidget uses.
 */
function MissionApprovalCard({ mission }: { mission: MissionResponse }) {
  const approve = useApproveMission()
  const reject = useRejectMission()
  const updatePlan = useUpdateMissionPlan()
  const canAct = useCanAct()  // PRD-292 §4.10: a viewer reads the plan; Approve, Edit and Reject are not drawn
  const [editing, setEditing] = useState(false)
  const busy = approve.isLoading || reject.isLoading || updatePlan.isLoading

  const cost = missionCostLabel(mission)
  const tasks = planTasks(mission)

  const handleApprove = async () => {
    try {
      await approve.mutateAsync({ id: mission.id, body: {} })
      toast.success('Mission approved — execution started')
    } catch {
      toast.error('Failed to approve mission')
    }
  }

  const handleReject = async () => {
    try {
      await reject.mutateAsync({ id: mission.id, body: { reason: 'Rejected from approvals inbox' } })
      toast.info('Mission plan rejected')
    } catch {
      toast.error('Failed to reject mission')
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
          <p className="text-sm font-medium truncate">
            {mission.goal || 'Mission'}
            <span className="text-xs text-muted-foreground"> · Mission</span>
          </p>
          <p className="text-xs text-muted-foreground mt-0.5">
            Requested {whenLabel(mission.created_at)}
            {cost && <> · {cost}</>}
          </p>
        </div>
        <span
          className="shrink-0 rounded px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide"
          style={{ color: statusTone(PENDING), border: `1px solid ${statusTone(PENDING)}` }}
        >
          awaiting approval
        </span>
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

      {canAct && <CardActions>
        <Button size="sm" variant="outline" disabled={busy} onClick={handleReject} className={CARD_ACTION_BUTTON}>
          <X className={CARD_ACTION_ICON} /> Reject
        </Button>
        <Button size="sm" variant="outline" disabled={busy} onClick={() => setEditing((v) => !v)} className={CARD_ACTION_BUTTON}>
          <Pencil className={CARD_ACTION_ICON} /> Edit
        </Button>
        <Button size="sm" disabled={busy} onClick={handleApprove} className={CARD_ACTION_BUTTON}>
          <Check className={CARD_ACTION_ICON} /> Approve
        </Button>
      </CardActions>}
    </div>
  )
}

/** What a person can still act on: missions waiting for their plan's approval, then approvals, newest first. */
function PendingSection({ missions, missionCount, grants, listLength, questionsOpen }: {
  readonly missions: readonly MissionResponse[]
  readonly missionCount: number
  readonly grants: readonly ListedGrant[]
  /** How many rows the list the approvals came from holds: only one full of waiting approvals leaves some out. */
  readonly listLength: number
  readonly questionsOpen: boolean
}) {
  const count = grants.length + missionCount
  return (
    <section>
      <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground mb-2">
        Pending {count > 0 && <span className="text-foreground">({grants.length === listLength ? countShown(count, listLength) : count})</span>}
      </h3>
      {count === 0 ? (
        <p className="flex items-center gap-2 text-sm text-muted-foreground">
          <Clock className="h-4 w-4" /> No approvals pending. Auto is running within its guardrails.
        </p>
      ) : (
        <div className="flex flex-col gap-2">
          {missions.map((m) => (
            <MissionApprovalCard key={m.id} mission={m} />
          ))}
          {grants.map((g) => (
            <GrantCard key={g.id} grant={g} />
          ))}
        </div>
      )}
      {questionsOpen && (
        <p className="mt-2 text-sm text-muted-foreground">
          Agents have open questions too. <Link href={QUESTIONS_HREF} className="underline underline-offset-2 hover:text-foreground">Answer them in Questions</Link>
        </p>
      )}
    </section>
  )
}

/** The answered approvals, with a filter by what the answer was. */
function DecidedSection({ grants }: { readonly grants: readonly ListedGrant[] }) {
  const [filter, setFilter] = useState<string>('all')
  const shown = filter === 'all' ? grants : grants.filter((g) => g.status === filter)
  return (
    <section>
      <div className="flex items-center justify-between mb-2">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Decided</h3>
        <select
          aria-label="Filter decided grants by status"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          className="rounded border border-border bg-background px-2 py-0.5 text-xs"
        >
          <option value="all">All</option>
          {DECIDED_STATUSES.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </div>
      {shown.length === 0 ? (
        <p className="text-sm text-muted-foreground">No decided grants{filter !== 'all' ? ` (${filter})` : ''}.</p>
      ) : (
        <div className="flex flex-col gap-2">
          {shown.map((g) => (
            <GrantCard key={g.id} grant={g} />
          ))}
        </div>
      )}
    </section>
  )
}

const NO_GRANTS: readonly ListedGrant[] = Object.freeze([])

export function ApprovalsInbox() {
  // The pending approvals are read on their own, so old answers never push a waiting one off the list.
  const approvals = useApprovalGrants(PENDING, 'approval')
  const everything = useApprovalGrants()
  // PRD-200 S3: parked missions are the second pending source (client-composed
  // from the existing state-filtered list — Q4, no new route). A missions-query
  // failure must not blank the grants inbox, so it defaults to empty rather than
  // gating the whole surface.
  const missions = useMissions({ state: 'awaiting_approval', limit: MISSIONS_PER_READ }).data

  const listed: readonly ListedGrant[] = approvals.data?.grants ?? NO_GRANTS
  const all: readonly ListedGrant[] = everything.data?.grants ?? NO_GRANTS
  const { waiting, expired } = useMemo(() => groupApprovals(listed), [listed])
  const decided = useMemo(() => all.filter((g) => g.status !== PENDING), [all])

  if (approvals.isLoading || everything.isLoading) {
    return <p className="text-sm text-muted-foreground p-3">Loading approvals…</p>
  }
  if (approvals.isError || everything.isError) {
    return (
      <p className="text-sm text-muted-foreground p-3">
        {grantsLoadErrorLine(approvals.error ?? everything.error, LOAD_ERROR, APPROVALS_REFUSAL_LINE)}
      </p>
    )
  }

  return (
    <div className="flex flex-col gap-4">
      <PendingSection
        missions={missions?.missions ?? []}
        missionCount={missions?.total ?? missions?.missions.length ?? 0}
        grants={waiting}
        listLength={listed.length}
        questionsOpen={all.some(isOpenQuestion)}
      />
      <ExpiredApprovals grants={expired} listLength={listed.length} />
      <DecidedSection grants={decided} />
    </div>
  )
}
