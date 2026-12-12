'use client'

/**
 * PRD-300, the page at rest (owner's decision of 12 Dec 2026) — the new dashboard's page content: the title and the
 * line naming the workspace's connected apps, then the description box; once a sentence is sent, the new dashboard
 * being described with the Tell Auto bar (../draft/new-dashboard.tsx, keyed by the workspace so what it keeps starts
 * afresh when the workspace changes). A draft from a chat opens here too. Only a manager makes a dashboard: anyone
 * else is taken to the Dashboards page.
 */
import { useEffect } from 'react'
import { useRouter } from 'next/navigation'

import { LoadingState } from '@/components/shared'
import { PageHeader } from '@/components/shared/page-header'
import { useIsWorkspaceManager } from '@/components/shared/page/use-workspace-manager'
import { useWorkspace } from '@/components/workspace-provider'
import { LOADING_DASHBOARDS, managerLede } from '@/lib/dashboards/labels'
import { NEW_DASHBOARD } from '@/lib/dashboards/labels-at-rest'

import { NewDashboard } from '../draft/new-dashboard'
import { DASHBOARDS_HREF } from './hrefs'

function ToDashboards() {
  const router = useRouter()
  useEffect(() => router.replace(DASHBOARDS_HREF), [router])
  return <LoadingState variant="page" label={LOADING_DASHBOARDS} />
}

export function NewDashboardHome() {
  const current = useWorkspace().workspace
  const manager = useIsWorkspaceManager()
  if (!manager) return <ToDashboards />
  return (
    <div className="flex w-full flex-col gap-4" data-testid="new-dashboard-home">
      <PageHeader title={NEW_DASHBOARD} titleAccent="" lede={managerLede(current?.name ?? '')} />
      <NewDashboard key={current?.id ?? ''} start="describe" />
    </div>
  )
}
