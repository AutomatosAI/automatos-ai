'use client'

/**
 * PRD-300 §5.10 (US-211) — the dashboards this person may open, as cards (`GET /api/dashboards`, `useDashboards`).
 * A manager's list has a heading with the workspace's name and the count. Anyone else's has none, and when nothing
 * is shared with them says so in the empty state's two lines. A manager with no dashboards yet sees nothing here:
 * what a first visit offers is drawn above the list (dashboards-home.tsx). Loading and a failed read look as on the
 * neighbouring Studio pages (`LoadingState`, `ErrorState` with Retry).
 */
import { LayoutDashboard } from 'lucide-react'

import { ErrorState, LoadingState } from '@/components/shared'
import { useDashboards } from '@/hooks/use-dashboards'
import {
  LIST_FAILED_TITLE,
  LOADING_DASHBOARDS,
  NOTHING_SHARED,
  NOTHING_SHARED_LINE,
  workspaceDashboards,
} from '@/lib/dashboards/labels'
import type { DashboardListItem } from '@/lib/dashboards/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { DashboardCard } from './dashboard-card'

export interface DashboardListProps {
  readonly manager: boolean
  readonly workspace: string
}

function NothingShared() {
  return (
    <div className="flex flex-col items-start gap-2 rounded-xl border border-dashed border-border p-7" data-testid="nothing-shared">
      <LayoutDashboard aria-hidden className="h-4 w-4 text-muted-foreground" />
      <p className="text-[15px] text-foreground">{NOTHING_SHARED}</p>
      <p className="text-[13px] text-muted-foreground">{NOTHING_SHARED_LINE}</p>
    </div>
  )
}

function Cards({ items, manager, workspace }: DashboardListProps & { items: readonly DashboardListItem[] }) {
  const now = new Date()
  return (
    <ul className="grid list-none gap-4 p-0 [grid-template-columns:repeat(auto-fill,minmax(300px,1fr))]">
      {items.map((item) => (
        <li key={item.id} className="min-w-0">
          <DashboardCard item={item} manager={manager} workspace={workspace} now={now} />
        </li>
      ))}
    </ul>
  )
}

export function DashboardList({ manager, workspace }: DashboardListProps) {
  const list = useDashboards()
  if (list.isLoading) return <LoadingState variant="cards" label={LOADING_DASHBOARDS} />
  if (list.isError) {
    return <ErrorState title={LIST_FAILED_TITLE} description={themeErrorMessage(list.error)} onRetry={() => void list.refetch()} />
  }
  const items = list.data ?? []
  if (items.length === 0) return manager ? null : <NothingShared />
  return (
    <section className="flex flex-col gap-4" aria-label={manager ? workspaceDashboards(workspace) : undefined}>
      {manager && (
        <div className="mt-2 flex items-baseline gap-3">
          <h2 className="font-serif text-xl font-medium">{workspaceDashboards(workspace)}</h2>
          <span className="text-[12.5px] text-muted-foreground" data-testid="dashboards-count">{items.length}</span>
        </div>
      )}
      <Cards items={items} manager={manager} workspace={workspace} />
    </section>
  )
}
