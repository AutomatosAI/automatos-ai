'use client'

/**
 * PRD-252 R1 — a ticket's pending approvals, inside the ticket.
 *
 * An approval row in Needs you opens the ticket at its approval
 * (`&question=<grant id>`, the one link format), and the card there is the one
 * the Governance inbox shows, with Grant and Deny. A grant the ticket's blocked
 * reason names already has its Approve button in the Blocked panel, so it is not
 * shown twice. A change to sign (PRD-316) is not shown here either: the ticket's own
 * Changes section shows it in full. Approvals are an owner's, admin's or editor's to give (PRD-266
 * D16; the API decides): a viewer's list is refused, so a viewer sees nothing here.
 *
 * PRD-315 2.1: an approval nobody gave in time still holds its ticket, and the server takes a late yes or no to it,
 * so it stays here with both buttons and says it is late. One whose ticket was cancelled or closed holds nothing: it
 * is left out.
 */

import { useEffect, useRef } from 'react'
import { ShieldCheck } from 'lucide-react'
import { useApprovalGrants } from '@/hooks/use-approval-grants'
import { parseBlockedReason } from './blocked-reason'
import { GrantCard } from '@/components/command-center/governance/approvals-inbox'
import { isChangeGrant } from '@/lib/changes/grant'
import type { ListedGrant } from '@/lib/governance/approval-groups'
import { questionTicketId } from '@/lib/ticket-links'
import { cn } from '@/lib/utils'

interface TicketApprovalsProps {
  taskId: string
  /** The ticket's blocked reason: the grant it names is the Blocked panel's to show. */
  blockedReason?: string | null
  focusGrantId?: number | null
}

const DECIDED_LATE = 'Not answered in time. You can still decide.'

function headingOf(grants: readonly ListedGrant[]): string {
  if (grants.every((grant) => grant.stopped_waiting === 'expired')) return DECIDED_LATE
  return grants.length === 1 ? 'Waiting for your approval' : `Waiting for ${grants.length} approvals`
}

export function TicketApprovals({ taskId, blockedReason, focusGrantId }: TicketApprovalsProps) {
  const { data } = useApprovalGrants('pending', 'approval')
  const shown = parseBlockedReason(blockedReason).grantId
  const listed: readonly ListedGrant[] = data?.grants ?? []
  const grants = listed.filter((g) => questionTicketId(g) === taskId && g.id !== shown && g.stopped_waiting !== 'ticket_ended' && !isChangeGrant(g))
  const focused = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    focused.current?.scrollIntoView?.({ block: 'nearest' })
  }, [focusGrantId, grants.length])

  if (grants.length === 0) return null
  return (
    <section className="space-y-2 mb-6" aria-label="Approvals on this ticket" data-testid="ticket-approvals">
      <div className="flex items-center gap-1.5 text-muted-foreground">
        <ShieldCheck className="w-3 h-3" />
        <h4 className="text-xs font-semibold uppercase tracking-wider">
          {headingOf(grants)}
        </h4>
      </div>
      {grants.map((g) => (
        <div
          key={g.id}
          ref={g.id === focusGrantId ? focused : undefined}
          data-focused={g.id === focusGrantId || undefined}
          className={cn('rounded', g.id === focusGrantId && 'ring-2 ring-[hsl(var(--warning))]/60')}
        >
          <GrantCard grant={g} />
        </div>
      ))}
    </section>
  )
}
