'use client'

/**
 * PRD-315 6.9: the approvals somebody has answered. A busy workspace has up to 200, and each is a full card, so they
 * are folded with their number, closed at first, and drawn a page at a time. The filter by answer is inside.
 */
import { useState } from 'react'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import { ShowMore, useFirstRows } from '@/components/shared/fold/show-more'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { countShown, type ListedGrant } from '@/lib/governance/approval-groups'
import { statusWord } from '@/lib/governance/approval-words'
import { cn } from '@/lib/utils'
import { GrantCard } from './grant-card'

const EVERY_ANSWER = 'all'
/** The store's values, in the order the filter offers them; each reads as `statusWord` says. */
const DECIDED_STATUSES = ['granted', 'denied', 'revoked', 'expired'] as const
const WHAT_THESE_ARE = 'What was approved, rejected or taken back. One still approved can be revoked here.'

function DecidedList({ grants }: { readonly grants: readonly ListedGrant[] }) {
  const list = useFirstRows(grants)
  if (grants.length === 0) return <p className="py-2 text-sm text-muted-foreground">None with this answer.</p>
  return (
    <div className="flex flex-col gap-2 py-2">
      {list.shown.map((grant) => <GrantCard key={grant.id} grant={grant} />)}
      <ShowMore list={list} />
    </div>
  )
}

export interface DecidedApprovalsProps {
  readonly grants: readonly ListedGrant[]
  /** How many rows the list these came from holds: a full one may have left some out. */
  readonly listLength: number
  readonly card: CardOpening
}

export function DecidedApprovals({ grants, listLength, card }: DecidedApprovalsProps) {
  const [filter, setFilter] = useState<string>(EVERY_ANSWER)
  if (grants.length === 0) return null
  const shown = filter === EVERY_ANSWER ? grants : grants.filter((grant) => grant.status === filter)
  return (
    <SettingsCard
      title={`Decided, ${countShown(grants.length, listLength)}`}
      description={WHAT_THESE_ARE}
      summary={WHAT_THESE_ARE}
      testId="decided-approvals"
      {...card}
    >
      <div className="flex justify-end py-2">
        <select
          aria-label="Show approvals by answer"
          value={filter}
          onChange={(event) => setFilter(event.target.value)}
          className={cn('rounded border border-border bg-background px-2 py-0.5 text-xs', FOCUS_RING, TOUCH_TARGET)}
        >
          <option value={EVERY_ANSWER}>All</option>
          {DECIDED_STATUSES.map((status) => <option key={status} value={status}>{statusWord(status)}</option>)}
        </select>
      </div>
      <DecidedList key={filter} grants={shown} />
    </SettingsCard>
  )
}
