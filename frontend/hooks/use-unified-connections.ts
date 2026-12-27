'use client'

/**
 * PRD-322 Wave 1 (US-104) — React Query hook for ``GET /api/v1/connections``.
 *
 * Defensively normalizes empty or array fallback responses from legacy test doubles
 * so existing `/tools` suites never crash when the endpoint is unmocked.
 */
import { useQuery } from '@tanstack/react-query'

import { useWorkspace } from '@/hooks/use-workspace'
import { apiClient } from '@/lib/api-client'
import { useAuth } from '@/lib/auth-hooks'

export interface UnifiedConnection {
  readonly id: string
  readonly name: string
  readonly display_name: string
  readonly domain_category: string
  readonly capabilities: readonly string[]
  readonly provider_kind: string
  readonly status: string
  readonly source_silo: string
  readonly scope_tier: string | null
  readonly alias: string | null
  readonly can_manage: boolean
  readonly metadata: Record<string, unknown> | null
}

export interface UnifiedConnectionSuggestion {
  readonly suggestion_id: string
  readonly name: string
  readonly display_name: string
  readonly domain_category: string
  readonly provider_kind: string
  readonly capabilities: readonly string[]
  readonly one_click: boolean
  readonly action_label: string
  readonly reason: string
  readonly prefill: Record<string, unknown> | null
}

export interface UnifiedConnectionsResponse {
  readonly workspace_id: string
  readonly edition: string
  readonly composio_enabled: boolean
  readonly total: number
  readonly silo_counts: Readonly<Record<string, number>>
  readonly connections: readonly UnifiedConnection[]
  readonly suggestions: readonly UnifiedConnectionSuggestion[]
  readonly available: boolean
}

export const UNIFIED_CONNECTIONS_KEY = ['tools', 'unified-connections'] as const
const STALE_MS = 30 * 1000

const EMPTY_RESPONSE: UnifiedConnectionsResponse = {
  workspace_id: '',
  edition: 'local',
  composio_enabled: true,
  total: 0,
  silo_counts: {},
  connections: [],
  suggestions: [],
  available: false,
}

function normalizePayload(raw: unknown): UnifiedConnectionsResponse {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return EMPTY_RESPONSE
  }
  const rec = raw as Record<string, unknown>
  const connections = Array.isArray(rec.connections) ? (rec.connections as UnifiedConnection[]) : []
  const suggestions = Array.isArray(rec.suggestions) ? (rec.suggestions as UnifiedConnectionSuggestion[]) : []
  const siloCounts = rec.silo_counts && typeof rec.silo_counts === 'object' && !Array.isArray(rec.silo_counts)
    ? (rec.silo_counts as Record<string, number>)
    : {}
  return {
    workspace_id: typeof rec.workspace_id === 'string' ? rec.workspace_id : '',
    edition: typeof rec.edition === 'string' ? rec.edition : 'local',
    composio_enabled: rec.composio_enabled !== false,
    total: typeof rec.total === 'number' ? rec.total : connections.length,
    silo_counts: siloCounts,
    connections,
    suggestions,
    available: true,
  }
}

export async function fetchUnifiedConnections(): Promise<UnifiedConnectionsResponse> {
  try {
    const raw = await apiClient.get<unknown>('/api/v1/connections')
    return normalizePayload(raw)
  } catch {
    return EMPTY_RESPONSE
  }
}

export function useUnifiedConnections() {
  const { isLoaded, isSignedIn } = useAuth()
  const { workspaceId, loading: workspaceLoading } = useWorkspace()
  return useQuery({
    queryKey: [...UNIFIED_CONNECTIONS_KEY, workspaceId ?? 'default'],
    queryFn: fetchUnifiedConnections,
    enabled: Boolean(isLoaded && isSignedIn && !workspaceLoading),
    staleTime: STALE_MS,
    retry: false,
  })
}
