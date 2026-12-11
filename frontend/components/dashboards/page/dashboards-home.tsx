'use client'

/**
 * PRD-300 (US-211) — the Dashboards page's content, in the page frame: the title and the line under it (a manager's
 * names the workspace's connected apps; anyone else's says the dashboards are those shared with everyone), a quiet
 * link to the components page for a manager, then the list.
 *
 * The one place the page's parts are mounted. A manager's list is drawn inside what they use to make a dashboard
 * (../draft/new-dashboard.tsx: the description box with the line of connected apps under it, the starting points on a
 * first visit, and a draft in place of the list); anyone else gets the list alone and no way to make or change one.
 * It is keyed by the workspace, so what it keeps (the chat a draft continues, Auto's note) starts afresh when the
 * workspace changes.
 */
import Link from 'next/link'

import { PageHeader } from '@/components/shared/page-header'
import { useIsWorkspaceManager } from '@/components/shared/page/use-workspace-manager'
import { useWorkspace } from '@/components/workspace-provider'
import { COMPONENTS_LINK, DASHBOARDS, managerLede, memberLede } from '@/lib/dashboards/labels'

import { NewDashboard } from '../draft/new-dashboard'
import { DashboardList } from './dashboard-list'
import { DASHBOARD_COMPONENTS_HREF } from './hrefs'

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

export function DashboardsHome() {
  const current = useWorkspace().workspace
  const workspace = current?.name ?? ''
  const manager = useIsWorkspaceManager()
  return (
    <div className="flex w-full max-w-[1240px] flex-col gap-4" data-testid="dashboards-home">
      <PageHeader
        title={DASHBOARDS}
        titleAccent=""
        lede={manager ? managerLede(workspace) : memberLede(workspace)}
        actions={manager ? <ComponentsLink /> : undefined}
      />
      {manager ? (
        <NewDashboard key={current?.id ?? ''} rest={<DashboardList manager workspace={workspace} />} />
      ) : (
        <DashboardList manager={false} workspace={workspace} />
      )}
    </div>
  )
}
