'use client'

/**
 * PRD-300 §5.13 (US-211) — what /dashboards and /dashboards/new draw before their content: they are there only while
 * the workspace has dashboards on (`GET /api/workspaces/current` → `dashboards`); otherwise the address is the app's
 * normal not-found, as /rooms is, and the menu does not serve the entry. While the workspace loads it waits, and a
 * workspace that failed to load says so with Retry.
 */
import type { ReactNode } from 'react'
import { notFound } from 'next/navigation'

import { ErrorState, LoadingState } from '@/components/shared'
import { useWorkspace } from '@/components/workspace-provider'
import { COMPONENTS_WORKSPACE_FAILED, LIST_FAILED_TITLE, LOADING_DASHBOARDS } from '@/lib/dashboards/labels'

export function DashboardsGate({ children }: { children: ReactNode }) {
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
  return <>{children}</>
}
