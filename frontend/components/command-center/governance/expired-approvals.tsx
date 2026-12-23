'use client'

/**
 * PRD-315 2.1: the approvals nobody waits for any more: not answered in time, or their ticket was cancelled or closed.
 *
 * One folded group under Pending, closed at first, so a busy workspace's old approvals do not bury the ones a person
 * can still act on. A row says what it was for and what became of it, and has no Approve or Reject. One that belongs to
 * a ticket links to it: a ticket that is still held is dealt with there.
 */
import { useState } from 'react'
import Link from 'next/link'

import { Button } from '@/components/ui/button'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { countShown, type ListedGrant } from '@/lib/governance/approval-groups'
import { ticketLabel } from '@/lib/grant-owner'
import { questionTicketId, ticketHref } from '@/lib/ticket-links'
import { approvalLead, approvalTicket, askedByLine, grantSubject, whenLabel } from './grant-words'

/** How many rows are drawn at first, and how many more each Show more adds. */
export const EXPIRED_PAGE = 20
const WHAT_THESE_ARE = 'Nobody answered these in time, or their ticket was cancelled or closed.'
const OPEN_ITS_TICKET = 'Open its ticket'

function whatBecameOfIt(grant: ListedGrant): string {
  if (grant.stopped_waiting === 'ticket_ended') return 'Its ticket was cancelled or closed'
  return `Expired ${whenLabel(grant.expires_at)}`
}

function ExpiredRow({ grant }: { readonly grant: ListedGrant }) {
  const ticketId = questionTicketId(grant)
  const asker = askedByLine(grant)
  // A tool's approval names its ticket; one that already leads with the ticket only links to it.
  const link = approvalTicket(grant) ? ticketLabel(grant.owner) ?? grantSubject(grant) : OPEN_ITS_TICKET
  return (
    <li className="flex min-w-0 flex-col gap-0.5 py-2.5" data-testid="expired-approval">
      <p className="truncate text-sm font-medium">{approvalLead(grant)}</p>
      <p className="truncate text-xs text-muted-foreground">
        {asker}{asker && ticketId && ' · '}
        {ticketId && <Link href={ticketHref(ticketId)} className="underline underline-offset-2 hover:text-foreground">{link}</Link>}
      </p>
      <p className="text-xs text-muted-foreground">Requested {whenLabel(grant.requested_at)} · {whatBecameOfIt(grant)}</p>
    </li>
  )
}

export interface ExpiredApprovalsProps {
  readonly grants: readonly ListedGrant[]
  /** How many rows the list these came from holds: a full one may have left some out. */
  readonly listLength: number
  readonly card: CardOpening
}

export function ExpiredApprovals({ grants, listLength, card }: ExpiredApprovalsProps) {
  const [shown, setShown] = useState(EXPIRED_PAGE)
  if (grants.length === 0) return null
  return (
    <SettingsCard
      title={`Expired, ${countShown(grants.length, listLength)}`}
      description={WHAT_THESE_ARE}
      summary={WHAT_THESE_ARE}
      testId="expired-approvals"
      {...card}
    >
      <ul className="m-0 flex list-none flex-col divide-y divide-border/60 p-0">
        {grants.slice(0, shown).map((grant) => <ExpiredRow key={grant.id} grant={grant} />)}
      </ul>
      {shown < grants.length && (
        <div className="py-2">
          <Button type="button" variant="ghost" size="sm" onClick={() => setShown((count) => count + EXPIRED_PAGE)}>
            Show more
          </Button>
        </div>
      )}
    </SettingsCard>
  )
}
