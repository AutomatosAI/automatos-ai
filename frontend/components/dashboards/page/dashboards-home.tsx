'use client'

/**
 * PRD-300 (US-211) — the Dashboards page's content, in the page frame: the title and the line under it (a manager's
 * names the workspace's connected apps; anyone else's says the dashboards are those shared with everyone), a quiet
 * link to the components page for a manager, then the list.
 *
 * The one place the page's parts are mounted. What a manager uses to make a dashboard (the description box with the
 * line of connected apps under it, and the starting points) belongs between the header and the list, at the place
 * marked in `DashboardsHome`, for a manager only; anyone else gets no way to make or change anything.
 */
import Link from 'next/link'

import { PageHeader } from '@/components/shared/page-header'
import { useIsWorkspaceManager } from '@/components/shared/page/use-workspace-manager'
import { useWorkspace } from '@/components/workspace-provider'
import { COMPONENTS_LINK, DASHBOARDS, managerLede, memberLede } from '@/lib/dashboards/labels'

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
  const workspace = useWorkspace().workspace?.name ?? ''
  const manager = useIsWorkspaceManager()
  return (
    <div className="flex w-full max-w-[1240px] flex-col gap-4" data-testid="dashboards-home">
      <PageHeader
        title={DASHBOARDS}
        titleAccent=""
        lede={manager ? managerLede(workspace) : memberLede(workspace)}
        actions={manager ? <ComponentsLink /> : undefined}
      />
      {/* A manager's description box and starting points go here, above the list, each behind `manager`. */}
      <DashboardList manager={manager} workspace={workspace} />
    </div>
  )
}
