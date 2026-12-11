'use client'

/**
 * PRD-300 §5.13 (US-212) — the bar above an open dashboard, in the family of a described page's bar (rounded-xl,
 * bordered card, 12 by 16): who made it ("Made by Auto", or the person's name where the server gives it); who can see it; when it was refreshed ("Refreshed 2 min
 * ago", or "Live: read as the page opens" for a dashboard with no source from a connected app); the actions; and
 * "Described as" with the sentence. While Refresh cannot be pressed, the line under the bar says when it can.
 *
 * Anyone who is not a manager gets the words and no control. A manager's who-can-see-it is a chip that opens the
 * dialog; their actions are in `BarActions`, the one place a control is added to the bar.
 */
import { useId } from 'react'
import { ChevronDown, Clock, History, Pencil } from 'lucide-react'

import { Button } from '@/components/ui/button'
import {
  CHANGE_THIS_DASHBOARD,
  DESCRIBED_AS,
  HISTORY,
  LIVE_LINE,
  MADE_BY_AUTO,
  NOT_REFRESHED_YET,
  madeByPerson,
  refreshAgainIn,
  refreshedAgo,
} from '@/lib/dashboards/labels'
import { relativeTime } from '@/lib/dashboards/format'
import type { DashboardRecord } from '@/lib/dashboards/types'

import { AudienceIcon, audienceWords } from '../page/audience'
import { OutlineChip } from '../page/chips'
import { BAR_BUTTON, BAR_ICON } from './bar-button'
import { MoreMenu } from './more-menu'
import { RefreshButton } from './refresh-button'
import type { RefreshControl } from './use-refresh-control'

export interface DashboardBarProps {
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
  /** Opens the editor; none while there is nothing to change (no version shown and no change held). */
  readonly onChangeDashboard?: () => void
  /** Opens the history. */
  readonly onHistory?: () => void
}

const OUTLINE_CHIP_BUTTON =
  'inline-flex h-[22px] items-center gap-1.5 whitespace-nowrap rounded-full border border-border bg-transparent px-2 text-[11.5px] font-medium text-foreground hover:bg-secondary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'

function Audience({ dashboard, manager, workspace, onWhoCanSee }: Pick<DashboardBarProps, 'dashboard' | 'manager' | 'workspace' | 'onWhoCanSee'>) {
  const words = audienceWords(dashboard.audience, workspace)
  if (!manager) {
    return (
      <span className="inline-flex items-center gap-1.5" data-testid="bar-audience">
        <AudienceIcon audience={dashboard.audience} />
        {words}
      </span>
    )
  }
  return (
    <button type="button" aria-haspopup="dialog" className={OUTLINE_CHIP_BUTTON} onClick={onWhoCanSee} data-testid="bar-audience">
      <AudienceIcon audience={dashboard.audience} />
      {words}
      <ChevronDown aria-hidden className="h-3.5 w-3.5" />
    </button>
  )
}

function MadeBy({ dashboard }: { dashboard: DashboardRecord }) {
  if (dashboard.made_by_auto) return <OutlineChip>{MADE_BY_AUTO}</OutlineChip>
  if (dashboard.created_by_name === null) return null
  return <span data-testid="bar-made-by">{madeByPerson(dashboard.created_by_name)}</span>
}

function RefreshedLine({ stored, refreshedAt }: { stored: boolean; refreshedAt: string | null }) {
  const words = !stored ? LIVE_LINE : refreshedAt === null ? NOT_REFRESHED_YET : refreshedAgo(relativeTime(refreshedAt, new Date()))
  return (
    <span className="inline-flex items-center gap-1.5 font-mono text-[12px]" data-testid="bar-refreshed">
      <Clock aria-hidden className="h-3.5 w-3.5" />
      {words}
    </span>
  )
}

/**
 * A manager's actions, in order. Refresh only for a shown dashboard that reads a connected app. Every other control
 * of the bar ("Change this dashboard", "History") is added here, between Refresh and More, in that order.
 */
type BarActionsProps = Pick<DashboardBarProps, 'stored' | 'shown' | 'control' | 'onWhoCanSee' | 'onDelete' | 'onChangeDashboard' | 'onHistory'>

function BarActions({ stored, shown, control, againId, onWhoCanSee, onDelete, onChangeDashboard, onHistory }: BarActionsProps & { againId: string }) {
  return (
    <div className="ml-auto flex flex-wrap gap-2" data-testid="bar-actions">
      {shown && stored && <RefreshButton control={control} againId={againId} />}
      {onChangeDashboard && (
        <Button type="button" size="sm" className={BAR_BUTTON} onClick={onChangeDashboard}>
          <Pencil aria-hidden className={BAR_ICON} />
          {CHANGE_THIS_DASHBOARD}
        </Button>
      )}
      {onHistory && (
        <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={onHistory}>
          <History aria-hidden className={BAR_ICON} />
          {HISTORY}
        </Button>
      )}
      <MoreMenu onWhoCanSee={onWhoCanSee} onDelete={onDelete} />
    </div>
  )
}

export function DashboardBar(props: DashboardBarProps) {
  const { dashboard, manager, shown, stored, refreshedAt, control } = props
  const againId = useId()
  return (
    <section aria-label={dashboard.title} className="flex flex-col gap-2.5 rounded-xl border border-border bg-card px-4 py-3" data-testid="dashboard-bar">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2.5">
        <div className="flex flex-wrap items-center gap-x-3.5 gap-y-1.5 text-[12.5px] text-muted-foreground">
          <MadeBy dashboard={dashboard} />
          <Audience {...props} />
          {shown && <RefreshedLine stored={stored} refreshedAt={refreshedAt} />}
        </div>
        {manager && <BarActions {...props} againId={againId} />}
      </div>
      {dashboard.described_as !== null && (
        <p className="text-[13px] text-muted-foreground">
          {DESCRIBED_AS} <q className="text-foreground">{dashboard.described_as}</q>
        </p>
      )}
      {manager && control.locked && (
        <p id={againId} className="text-[12px] text-muted-foreground" data-testid="refresh-again">
          {refreshAgainIn(control.waitSeconds)}
        </p>
      )}
    </section>
  )
}
