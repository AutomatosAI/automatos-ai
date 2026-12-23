'use client'

/**
 * ApprovalsInbox — PRD-196 S1 (P2-15, governance I.1).
 *
 * The front door for durable approvals: what a person can still decide first (./grant-card, and a Mission
 * waiting for its plan, ./mission-approval-card), then the ones nobody waits for any more (PRD-315 2.1,
 * ./expired-approvals) and the decided ones (PRD-315 6.9, ./decided-approvals), both folded with their
 * number. Pending holds what a person can still act on, so its number is the Command Center's for
 * approvals. Approve / Reject call the API gated to owners, admins and editors (PRD-266 D16; a member's or
 * viewer's 403 says so plainly), Revoke the ws-admin-gated one (PRD-196 S2); each refreshes on decision.
 */
import { useMemo } from 'react'
import Link from 'next/link'
import { Clock } from 'lucide-react'

import { useCardState } from '@/components/shared/fold/use-card-state'
import { useApprovalGrants } from '@/hooks/use-approval-grants'
import { useMissions } from '@/hooks/use-missions-api'
import { countShown, groupApprovals, isOpenQuestion, type ListedGrant } from '@/lib/governance/approval-groups'
import { APPROVALS_REFUSAL_LINE, grantsLoadErrorLine } from '@/lib/grant-refusal'
import { QUESTIONS_HREF } from '@/lib/ticket-links'
import type { MissionResponse } from '@/types/missions'
import { DecidedApprovals } from './decided-approvals'
import { ExpiredApprovals } from './expired-approvals'
import { GrantCard } from './grant-card'
import { MissionApprovalCard } from './mission-approval-card'

const PENDING = 'pending'
const LOAD_ERROR = 'Could not load approvals.'
/** The most missions one read answers (`GET /api/missions`); its `total` counts them all. */
const MISSIONS_PER_READ = 100
const EXPIRED_CARD = 'expired'
const DECIDED_CARD = 'decided'
const CARD_IDS = [EXPIRED_CARD, DECIDED_CARD] as const
/** Where this browser keeps which groups are open. */
const KEPT_AS = 'governance.approvals'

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
  const cards = useCardState(CARD_IDS, 'closed', KEPT_AS)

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
      <ExpiredApprovals grants={expired} listLength={listed.length} card={cards.bind(EXPIRED_CARD)} />
      <DecidedApprovals grants={decided} listLength={all.length} card={cards.bind(DECIDED_CARD)} />
    </div>
  )
}
