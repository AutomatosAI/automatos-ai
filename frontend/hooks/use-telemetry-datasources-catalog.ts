/**
 * PRD-311 Wave 1 — React Query hook for workspace Telemetry Datasources used by the Agent Tools tab.
 */
import { useQuery } from '@tanstack/react-query'

import { useWorkspace } from '@/components/workspace-provider'
import { listTelemetryDatasources, type TelemetryDatasource } from '@/lib/api/datasources'

export const telemetryDatasourceQueryKeys = {
  list: (workspaceId: string | null) => ['telemetry-datasources', workspaceId, 'list'] as const,
}

export function useTelemetryDatasourcesCatalog() {
  const { workspace } = useWorkspace()
  const workspaceId = workspace?.id ?? null
  const canManage = workspace ? workspace.role === 'owner' || workspace.role === 'admin' : true
  const query = useQuery<TelemetryDatasource[]>({
    queryKey: telemetryDatasourceQueryKeys.list(workspaceId),
    enabled: !!workspaceId,
    queryFn: () => listTelemetryDatasources(),
    staleTime: 15_000,
  })
  return { ...query, canManage }
}
