'use client'

import { notFound, useParams } from 'next/navigation'

import { OpenDashboard } from '@/components/dashboards/open/open-dashboard'
import { MainLayout } from '@/components/layout/main-layout'
import { ErrorState, LoadingState } from '@/components/shared'
import { useWorkspace } from '@/components/workspace-provider'
import { COMPONENTS_WORKSPACE_FAILED, DASHBOARD_FAILED_TITLE, LOADING_DASHBOARD } from '@/lib/dashboards/labels'

/**
 * PRD-300 §5.8, §5.13 (US-212) — /dashboards/<id>: one dashboard, open. It is there only while the workspace has
 * dashboards on (`GET /api/workspaces/current` → `dashboards`); otherwise the address is the app's normal
 * not-found, as /dashboards is. An id the server answers 404 for is the same not-found (../../components/dashboards/
 * open/open-dashboard.tsx).
 */
export const dynamic = 'force-dynamic'

function idOf(params: Record<string, string | string[]> | null): string {
  const id = params?.id
  return typeof id === 'string' ? id : ''
}

function DashboardGate({ id }: { id: string }) {
  const { workspace, isLoading, error, refreshWorkspace } = useWorkspace()
  if (isLoading && !workspace) return <LoadingState variant="page" label={LOADING_DASHBOARD} />
  if (!workspace) {
    return (
      <ErrorState
        title={DASHBOARD_FAILED_TITLE}
        description={error ? COMPONENTS_WORKSPACE_FAILED : undefined}
        onRetry={() => void refreshWorkspace()}
      />
    )
  }
  if (workspace.dashboards !== true || id === '') notFound()
  return <OpenDashboard id={id} />
}

export default function DashboardPage() {
  const id = idOf(useParams())
  return (
    <MainLayout>
      <DashboardGate id={id} />
    </MainLayout>
  )
}
