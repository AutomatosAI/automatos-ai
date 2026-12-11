'use client'

/**
 * PRD-300 §5.4 (US-211) — one dashboard on the Dashboards page, as a card that opens it: its title, the sentence it
 * was described with, "Made by Auto" where it was, who can see it and when it changed. A manager also sees what
 * waits: "Waiting for approval" with its two lines for a dashboard never shown yet (listed to managers only), and "A
 * change is waiting for approval" for a shown dashboard with a waiting version. Anyone else gets the same card with
 * neither chip.
 */
import Link from 'next/link'

import {
  CHANGE_WAITING,
  MADE_BY_AUTO,
  NEVER_APPROVED_LINE,
  WAITING_FOR_APPROVAL,
  onceApproved,
} from '@/lib/dashboards/labels'
import type { DashboardListItem } from '@/lib/dashboards/types'

import { AudienceIcon, audienceWords } from './audience'
import { cardTime } from './card-time'
import { OutlineChip, WaitingChip } from './chips'
import { dashboardHref } from './hrefs'

const CARD =
  'flex h-full flex-col gap-2.5 rounded-xl border border-border bg-card p-4 text-foreground no-underline transition-colors hover:border-foreground/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2'

export interface DashboardCardProps {
  readonly item: DashboardListItem
  /** The viewer manages the workspace: only then are the waiting chips drawn. */
  readonly manager: boolean
  readonly workspace: string
  readonly now: Date
}

function CardFoot({ item, workspace, now }: Omit<DashboardCardProps, 'manager'>) {
  const who = audienceWords(item.audience, workspace)
  return (
    <div className="mt-auto flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[12px] text-muted-foreground">
      {item.made_by_auto && <OutlineChip>{MADE_BY_AUTO}</OutlineChip>}
      <span className="inline-flex items-center gap-1.5">
        <AudienceIcon audience={item.audience} />
        {item.shown || item.audience === 'managers' ? who : onceApproved(who)}
      </span>
      <span className="font-mono text-[11px]">{cardTime(item, now)}</span>
    </div>
  )
}

export function DashboardCard({ item, manager, workspace, now }: DashboardCardProps) {
  const neverShown = manager && !item.shown
  const changeWaiting = manager && item.shown && item.waiting === true
  return (
    <Link href={dashboardHref(item.id)} className={CARD} data-testid="dashboard-card">
      {neverShown && <WaitingChip>{WAITING_FOR_APPROVAL}</WaitingChip>}
      <h3 className="font-serif text-[19px] font-medium leading-snug tracking-[-0.01em]">{item.title}</h3>
      {item.described_as !== null && (
        <p className="text-[13px] text-muted-foreground">
          <q>{item.described_as}</q>
        </p>
      )}
      {neverShown && <p className="text-[12.5px] text-foreground">{NEVER_APPROVED_LINE}</p>}
      {changeWaiting && <WaitingChip>{CHANGE_WAITING}</WaitingChip>}
      <CardFoot item={item} workspace={workspace} now={now} />
    </Link>
  )
}
