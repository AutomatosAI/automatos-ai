'use client'

/**
 * PRD-300 (US-211) and the page at rest (owner's decision of 12 Dec 2026) — the Dashboards page's content. The saved
 * dashboards are the side menu's sub-entries under Dashboards (components/layout/nav-sub-entries/dashboard-entries.ts),
 * so this page holds no list of its own:
 *
 * - With dashboards this person may open (`GET /api/dashboards`), it opens the first of them, the one the menu's
 *   Dashboards entry goes to.
 * - With none, a manager gets the first visit: the title, the line naming the workspace's connected apps, a quiet
 *   link to the components page, and a starting point drawn full width (../draft/new-dashboard.tsx, keyed by the
 *   workspace so what it keeps starts afresh when the workspace changes). Anyone else gets the empty state's two lines.
 *
 * Loading and a failed read look as on the neighbouring Studio pages (`LoadingState`, `ErrorState` with Retry).
 */
import Link from 'next/link'
import { useEffect } from 'react'
import { useRouter } from 'next/navigation'
import { LayoutDashboard } from 'lucide-react'

import { ErrorState, LoadingState } from '@/components/shared'
import { PageHeader } from '@/components/shared/page-header'
import { useIsWorkspaceManager } from '@/components/shared/page/use-workspace-manager'
import { useWorkspace } from '@/components/workspace-provider'
import { useDashboards } from '@/hooks/use-dashboards'
import {
  COMPONENTS_LINK,
  DASHBOARDS,
  LIST_FAILED_TITLE,
  LOADING_DASHBOARDS,
  NOTHING_SHARED,
  NOTHING_SHARED_LINE,
  managerLede,
  memberLede,
} from '@/lib/dashboards/labels'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { NewDashboard } from '../draft/new-dashboard'
import { DASHBOARD_COMPONENTS_HREF, dashboardHref } from './hrefs'

function ComponentsLink() {
  return (
    <Link
      href={DASHBOARD_COMPONENTS_HREF}
      className="text-[12.5px] text-muted-foreground underline-offset-4 hover:text-foreground hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
    >
      {COMPONENTS_LINK}
    </Link>
  )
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

/** Opens `id`'s dashboard in place of this address (the back button does not return here). */
function OpenFirst({ id }: { id: string }) {
  const router = useRouter()
  useEffect(() => router.replace(dashboardHref(id)), [router, id])
  return <LoadingState variant="page" label={LOADING_DASHBOARDS} />
}

function FirstVisit({ manager }: { manager: boolean }) {
  const current = useWorkspace().workspace
  const workspace = current?.name ?? ''
  return (
    <div className="flex w-full flex-col gap-4" data-testid="dashboards-home">
      <PageHeader
        title={DASHBOARDS}
        titleAccent=""
        lede={manager ? managerLede(workspace) : memberLede(workspace)}
        actions={manager ? <ComponentsLink /> : undefined}
      />
      {manager ? <NewDashboard key={current?.id ?? ''} start="starting-point" /> : <NothingShared />}
    </div>
  )
}

export function DashboardsHome() {
  const manager = useIsWorkspaceManager()
  const list = useDashboards()
  if (list.isLoading) return <LoadingState variant="page" label={LOADING_DASHBOARDS} />
  if (list.isError) {
    return <ErrorState title={LIST_FAILED_TITLE} description={themeErrorMessage(list.error)} onRetry={() => void list.refetch()} />
  }
  const first = list.data?.[0]
  if (first !== undefined) return <OpenFirst id={first.id} />
  return <FirstVisit manager={manager} />
}
