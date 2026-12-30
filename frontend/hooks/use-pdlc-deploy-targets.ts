'use client'

/**
 * PRD-327 Wave 1 (US-104) — React Query hook for ``GET /api/v1/pdlc/deploy-targets``.
 *
 * Fails gracefully (returning an empty list) when PDLC is disabled, unauthorized (403/404),
 * or mocked with non-matching shapes in legacy `/tools` tests.
 */
import { useQuery } from '@tanstack/react-query'

import { useWorkspace } from '@/hooks/use-workspace'
import { apiClient } from '@/lib/api-client'
import { useAuth } from '@/lib/auth-hooks'
import type {
  ListPdlcDeployTargetsResponse,
  PdlcDeployTargetProviderRecord,
  PdlcDeployTargetRecord,
} from '@/lib/api/pdlc-deploy-targets'

export const PDLC_DEPLOY_TARGETS_KEY = ['pdlc', 'deploy-targets'] as const
const STALE_MS = 30 * 1000

const EMPTY_TARGETS: ListPdlcDeployTargetsResponse = {
  targets: [],
  providers: [],
}

function normalizeTargetsPayload(raw: unknown): ListPdlcDeployTargetsResponse {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return EMPTY_TARGETS
  }
  const rec = raw as Record<string, unknown>
  if (!Array.isArray(rec.targets)) {
    return EMPTY_TARGETS
  }
  const targets = rec.targets as PdlcDeployTargetRecord[]
  const providers = Array.isArray(rec.providers)
    ? (rec.providers as PdlcDeployTargetProviderRecord[])
    : []
  return { targets, providers }
}

export async function fetchOptionalPdlcDeployTargets(): Promise<ListPdlcDeployTargetsResponse> {
  try {
    const raw = await apiClient.get<unknown>('/api/v1/pdlc/deploy-targets')
    return normalizeTargetsPayload(raw)
  } catch {
    return EMPTY_TARGETS
  }
}

export function usePdlcDeployTargets(enabled = true) {
  const { isLoaded, isSignedIn } = useAuth()
  const { workspaceId, loading: workspaceLoading } = useWorkspace()
  return useQuery({
    queryKey: [...PDLC_DEPLOY_TARGETS_KEY, workspaceId ?? 'default'],
    queryFn: fetchOptionalPdlcDeployTargets,
    enabled: Boolean(enabled && isLoaded && isSignedIn && !workspaceLoading),
    staleTime: STALE_MS,
    retry: false,
  })
}
