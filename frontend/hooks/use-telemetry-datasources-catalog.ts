/**
 * PRD-311 Wave 1 — React Query hook for workspace Telemetry Datasources used by the Agent Tools tab.
 */
import { useQuery } from '@tanstack/react-query'

import { useWorkspace } from '@/components/workspace-provider'
import type { ApiHttpError } from '@/lib/api-client'
import { listTelemetryDatasources, type TelemetryDatasource } from '@/lib/api/datasources'

export const telemetryDatasourceQueryKeys = {
  list: (workspaceId: string | null) => ['telemetry-datasources', workspaceId, 'list'] as const,
}

function isNotFoundError(err: unknown): boolean {
  return Boolean(err && typeof err === 'object' && (err as ApiHttpError).status === 404)
}

export function useTelemetryDatasourcesCatalog() {
  const { workspace } = useWorkspace()
  const workspaceId = workspace?.id ?? null
  const dashboardsOff = workspace?.dashboards === false
  const canManage = workspace ? workspace.role === 'owner' || workspace.role === 'admin' : true
  const query = useQuery<TelemetryDatasource[]>({
    queryKey: telemetryDatasourceQueryKeys.list(workspaceId),
    enabled: Boolean(workspaceId) && !dashboardsOff,
    queryFn: () => listTelemetryDatasources(),
    retry: (failureCount, error) => !isNotFoundError(error) && failureCount < 2,
    staleTime: 15_000,
  })
  const isUnavailable = dashboardsOff || isNotFoundError(query.error)
  return { ...query, canManage, isUnavailable }
}
