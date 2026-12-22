'use client'

/**
 * PRD-315 2.1: the approvals nobody waits for any more: not answered in time, or their ticket was cancelled or closed.
 *
 * One folded group under Pending, closed at first, so a busy workspace's old approvals do not bury the ones a person
 * can still act on. A row says what it was for and what became of it, and has no Grant or Deny. One that belongs to a
 * ticket links to it: a ticket that is still held is dealt with there.
 */
import { useState } from 'react'
import Link from 'next/link'

import { Button } from '@/components/ui/button'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { useCardState } from '@/components/settings/parts/use-card-state'
import { countShown, type ListedGrant } from '@/lib/governance/approval-groups'
import { agentLabel, ticketLabel } from '@/lib/grant-owner'
import { questionTicketId, ticketHref } from '@/lib/ticket-links'
import { grantAction, grantSubject, whenLabel } from './grant-words'

/** How many rows are drawn at first, and how many more each Show more adds. */
export const EXPIRED_PAGE = 20
const CARD = 'expired'
const CARD_IDS = [CARD] as const
/** Where this browser keeps whether the group is open. */
const KEPT_AS = 'governance.approvals'
const WHAT_THESE_ARE = 'Nobody answered these in time, or their ticket was cancelled or closed.'

function whatBecameOfIt(grant: ListedGrant): string {
  if (grant.stopped_waiting === 'ticket_ended') return 'Its ticket was cancelled or closed'
  return `Expired ${whenLabel(grant.expires_at)}`
}

function ExpiredRow({ grant }: { readonly grant: ListedGrant }) {
  const ticketId = questionTicketId(grant)
  const subject = ticketLabel(grant.owner) ?? grantSubject(grant)
  return (
    <li className="flex min-w-0 flex-col gap-0.5 py-2.5" data-testid="expired-approval">
      <p className="truncate text-sm font-medium">{grantAction(grant)}</p>
      <p className="truncate text-xs text-muted-foreground">
        {grant.owner?.agent && <>{agentLabel(grant.owner)}{subject && ' · '}</>}
        {subject && (ticketId
          ? <Link href={ticketHref(ticketId)} className="underline underline-offset-2 hover:text-foreground">{subject}</Link>
          : subject)}
      </p>
      <p className="text-xs text-muted-foreground">Requested {whenLabel(grant.requested_at)} · {whatBecameOfIt(grant)}</p>
    </li>
  )
}

export interface ExpiredApprovalsProps {
  readonly grants: readonly ListedGrant[]
  /** How many rows the list these came from holds: a full one may have left some out. */
  readonly listLength: number
}

export function ExpiredApprovals({ grants, listLength }: ExpiredApprovalsProps) {
  const cards = useCardState(CARD_IDS, 'closed', KEPT_AS)
  const [shown, setShown] = useState(EXPIRED_PAGE)
  if (grants.length === 0) return null
  return (
    <SettingsCard
      title={`Expired, ${countShown(grants.length, listLength)}`}
      description={WHAT_THESE_ARE}
      summary={WHAT_THESE_ARE}
      testId="expired-approvals"
      {...cards.bind(CARD)}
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
