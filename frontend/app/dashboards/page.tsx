'use client'

import { notFound } from 'next/navigation'

import { DashboardsHome } from '@/components/dashboards/page/dashboards-home'
import { MainLayout } from '@/components/layout/main-layout'
import { ErrorState, LoadingState } from '@/components/shared'
import { useWorkspace } from '@/components/workspace-provider'
import { COMPONENTS_WORKSPACE_FAILED, LIST_FAILED_TITLE, LOADING_DASHBOARDS } from '@/lib/dashboards/labels'

/**
 * PRD-300 §5.13 (US-211) — /dashboards: the workspace's dashboards. It is there only while the workspace has
 * dashboards on (`GET /api/workspaces/current` → `dashboards`); otherwise the address is the app's normal
 * not-found, as /rooms does, and the menu does not serve the entry. Host-owned: no theme can replace it, and a
 * theme's frame draws around it through MainLayout.
 */
export const dynamic = 'force-dynamic'

function DashboardsGate() {
  const { workspace, isLoading, error, refreshWorkspace } = useWorkspace()
  if (isLoading && !workspace) return <LoadingState variant="page" label={LOADING_DASHBOARDS} />
  if (!workspace) {
    return (
      <ErrorState
        title={LIST_FAILED_TITLE}
        description={error ? COMPONENTS_WORKSPACE_FAILED : undefined}
        onRetry={() => void refreshWorkspace()}
      />
    )
  }
  if (workspace.dashboards !== true) notFound()
  return <DashboardsHome />
}

export default function DashboardsPage() {
  return (
    <MainLayout>
      <DashboardsGate />
    </MainLayout>
  )
}
