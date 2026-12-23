'use client'

import { notFound } from 'next/navigation'

import { DashboardComponents } from '@/components/dashboards/tiles/components-page/dashboard-components'
import { MainLayout } from '@/components/layout/main-layout'
import { ErrorState, LoadingState } from '@/components/shared'
import { useWorkspace } from '@/components/workspace-provider'
import {
  COMPONENTS_FAILED_TITLE,
  COMPONENTS_LOADING,
  COMPONENTS_WORKSPACE_FAILED,
} from '@/lib/dashboards/labels'

/**
 * PRD-300 §5.14 (US-218) — /dashboards/components: every component a dashboard may hold, with sample content, and
 * each tile state on a Stat and a Chart, for a person who makes themes. It is there only while the workspace has
 * dashboards on (`GET /api/workspaces/current` → `dashboards`); otherwise the address is the app's normal
 * not-found, as /rooms does. It calls no route of its own.
 */
export const dynamic = 'force-dynamic'

function ComponentsGate() {
  const { workspace, isLoading, error, refreshWorkspace } = useWorkspace()
  if (isLoading && !workspace) return <LoadingState variant="page" label={COMPONENTS_LOADING} />
  if (!workspace) {
    return (
      <ErrorState
        title={COMPONENTS_FAILED_TITLE}
        description={error ? COMPONENTS_WORKSPACE_FAILED : undefined}
        onRetry={() => void refreshWorkspace()}
      />
    )
  }
  if (workspace.dashboards !== true) notFound()
  return <DashboardComponents />
}

export default function DashboardComponentsPage() {
  return (
    <MainLayout>
      <ComponentsGate />
    </MainLayout>
  )
}
