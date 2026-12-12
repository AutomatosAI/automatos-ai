'use client'

/**
 * PRD-300, the page at rest (owner's decision of 12 Dec 2026) — the "⋯" menu beside a dashboard's title. It holds
 * what the bar above the dashboard used to show, so the page at rest is only the tiles:
 *
 * - for anyone, under "About this dashboard": who made it ("Made by Auto", or the person the server names), who can
 *   see it, when it was refreshed ("Refreshed 2 min ago", or "Live: read as the page opens" for a dashboard with no
 *   source from a connected app) and the sentence it was described with;
 * - for a manager, the actions: Refresh (only for a shown dashboard that reads a connected app; while it cannot be
 *   pressed it says so, and the line under it says when it can), History, Who can see it, the components page, then
 *   Delete this dashboard.
 *
 * The app's own dropdown, not modal, so the dialog or sheet an item opens takes the focus cleanly once it closes.
 */
import Link from 'next/link'
import { useId } from 'react'
import { Clock, History, LayoutGrid, Loader2, MoreHorizontal, RefreshCw, Trash2, Users } from 'lucide-react'

import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { relativeTime } from '@/lib/dashboards/format'
import {
  COMPONENTS_LINK,
  DELETE_THIS_DASHBOARD,
  DESCRIBED_AS,
  HISTORY,
  LIVE_LINE,
  MADE_BY_AUTO,
  MORE_FOR_DASHBOARD,
  NOT_REFRESHED_YET,
  REFRESH,
  REFRESHED_JUST_NOW,
  REFRESHING,
  WHO_CAN_SEE,
  madeByPerson,
  refreshAgainIn,
  refreshedAgo,
} from '@/lib/dashboards/labels'
import { ABOUT_THIS_DASHBOARD } from '@/lib/dashboards/labels-at-rest'
import type { DashboardRecord } from '@/lib/dashboards/types'
import { cn } from '@/lib/utils'

import { AudienceIcon, audienceWords } from '../page/audience'
import { DASHBOARD_COMPONENTS_HREF } from '../page/hrefs'
import { BAR_BUTTON, BAR_ICON } from './bar-button'
import type { RefreshControl } from './use-refresh-control'

const ITEM = 'gap-2 text-[13px]'
const FACT = 'flex items-center gap-1.5 px-2 py-0.5 text-[12.5px] text-muted-foreground'

export interface DashboardMenuProps {
  readonly dashboard: DashboardRecord
  readonly manager: boolean
  readonly workspace: string
  /** A version is shown: only then is there a refresh line. */
  readonly shown: boolean
  /** The shown version reads a connected app: only then is there a Refresh and a refresh time. */
  readonly stored: boolean
  readonly refreshedAt: string | null
  readonly control: RefreshControl
  readonly onWhoCanSee: () => void
  readonly onDelete: () => void
  readonly onHistory: () => void
}

type FactsProps = Pick<DashboardMenuProps, 'dashboard' | 'workspace' | 'shown' | 'stored' | 'refreshedAt'>

function madeByWords(dashboard: DashboardRecord): string | null {
  if (dashboard.made_by_auto) return MADE_BY_AUTO
  return dashboard.created_by_name === null ? null : madeByPerson(dashboard.created_by_name)
}

function refreshedWords(stored: boolean, refreshedAt: string | null): string {
  if (!stored) return LIVE_LINE
  return refreshedAt === null ? NOT_REFRESHED_YET : refreshedAgo(relativeTime(refreshedAt, new Date()))
}

/** Who made it, who can see it, when it was refreshed and what it was described as: words, not items. */
function Facts({ dashboard, workspace, shown, stored, refreshedAt }: FactsProps) {
  const madeBy = madeByWords(dashboard)
  return (
    <div className="flex flex-col gap-1 pb-1.5" data-testid="dashboard-facts">
      <DropdownMenuLabel className="text-[12px] font-semibold">{ABOUT_THIS_DASHBOARD}</DropdownMenuLabel>
      {madeBy !== null && <p className={FACT} data-testid="fact-made-by">{madeBy}</p>}
      <p className={FACT} data-testid="fact-audience">
        <AudienceIcon audience={dashboard.audience} />
        {audienceWords(dashboard.audience, workspace)}
      </p>
      {shown && (
        <p className={cn(FACT, 'font-mono text-[12px]')} data-testid="fact-refreshed">
          <Clock aria-hidden className={BAR_ICON} />
          {refreshedWords(stored, refreshedAt)}
        </p>
      )}
      {dashboard.described_as !== null && (
        <p className="px-2 text-[12.5px] text-muted-foreground" data-testid="fact-described-as">
          {DESCRIBED_AS} <q className="text-foreground">{dashboard.described_as}</q>
        </p>
      )}
    </div>
  )
}

/** Refresh in its three looks: at rest, while the answer is out, and locked after it (with when it can be pressed again). */
function RefreshItem({ control }: { control: RefreshControl }) {
  const againId = useId()
  const locked = control.locked && !control.asking
  const words = control.asking ? REFRESHING : locked && control.done ? REFRESHED_JUST_NOW : REFRESH
  const Icon = control.asking ? Loader2 : RefreshCw
  return (
    <>
      <DropdownMenuItem
        className={ITEM}
        disabled={control.asking || locked}
        aria-describedby={locked ? againId : undefined}
        onSelect={control.ask}
      >
        <Icon aria-hidden className={cn(BAR_ICON, control.asking && 'animate-spin')} />
        {words}
      </DropdownMenuItem>
      {locked && (
        <p id={againId} className="px-2 pb-1 text-[12px] text-muted-foreground" data-testid="refresh-again">
          {refreshAgainIn(control.waitSeconds)}
        </p>
      )}
    </>
  )
}

type ActionsProps = Pick<DashboardMenuProps, 'shown' | 'stored' | 'control' | 'onWhoCanSee' | 'onDelete' | 'onHistory'>

/** A manager's actions, in order. */
function ManagerActions({ shown, stored, control, onWhoCanSee, onDelete, onHistory }: ActionsProps) {
  return (
    <>
      <DropdownMenuSeparator />
      {shown && stored && <RefreshItem control={control} />}
      <DropdownMenuItem className={ITEM} onSelect={onHistory}>
        <History aria-hidden className={BAR_ICON} />
        {HISTORY}
      </DropdownMenuItem>
      <DropdownMenuItem className={ITEM} onSelect={onWhoCanSee}>
        <Users aria-hidden className={BAR_ICON} />
        {WHO_CAN_SEE}
      </DropdownMenuItem>
      <DropdownMenuItem className={ITEM} asChild>
        <Link href={DASHBOARD_COMPONENTS_HREF}>
          <LayoutGrid aria-hidden className={BAR_ICON} />
          {COMPONENTS_LINK}
        </Link>
      </DropdownMenuItem>
      <DropdownMenuSeparator />
      <DropdownMenuItem className={`${ITEM} text-destructive`} onSelect={onDelete}>
        <Trash2 aria-hidden className={BAR_ICON} />
        {DELETE_THIS_DASHBOARD}
      </DropdownMenuItem>
    </>
  )
}

export function DashboardMenu(props: DashboardMenuProps) {
  return (
    <DropdownMenu modal={false}>
      <DropdownMenuTrigger asChild>
        <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} aria-label={MORE_FOR_DASHBOARD}>
          <MoreHorizontal aria-hidden className={BAR_ICON} />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-[260px]">
        <Facts {...props} />
        {props.manager && <ManagerActions {...props} />}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
