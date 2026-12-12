'use client'

/**
 * PRD-301 §4.4 (US-204) — the Studio look the signed-in person sees in the open workspace
 * (GET /api/themes/studio-look/resolved), for the page's painter and the first paint's next request.
 *
 * Asked only while the style is exactly Studio: Classic takes no look (D4), and an installed theme keeps
 * its own looks (D5), even though useIsStudio() is true under a theme drawn on Studio. The key is
 * RESOLVED_STUDIO_LOOK_QUERY_KEY with the workspace after it, so a save that invalidates
 * STUDIO_LOOK_QUERY_KEY (its prefix) repaints the page, and two workspaces never share an answer. The
 * answer is checked where it enters (lib/studio-look/parse.ts): one off the contract is a failed read,
 * never half a look.
 */
import { useQuery } from '@tanstack/react-query'

import { useWorkspaceOptional } from '@/components/workspace-provider'
import { useUiStyleOptional } from '@/contexts/ui-style-context'
import { apiClient } from '@/lib/api-client'
import type { ResolvedStudioLook } from '@/lib/studio-look/contract'
import { parseResolvedStudioLook } from '@/lib/studio-look/parse'
import { RESOLVED_STUDIO_LOOK_QUERY_KEY } from '@/lib/studio-look/query-keys'
import type { UiStyle } from '@/lib/ui-style'

const STUDIO_STYLE: UiStyle = 'studio'

export const RESOLVED_STUDIO_LOOK_REFUSED = 'The server sent a Studio look this page cannot read.'

/** True only while the style is Studio itself: not Classic, not an installed theme drawn on Studio. */
export function useStudioLookApplies(): boolean {
  return useUiStyleOptional()?.style === STUDIO_STYLE
}

export function resolvedStudioLookQueryKey(workspaceId: string | null) {
  return [...RESOLVED_STUDIO_LOOK_QUERY_KEY, workspaceId] as const
}

/** The resolved look, checked; throws when the answer is off the contract. */
export async function fetchResolvedStudioLook(): Promise<ResolvedStudioLook> {
  const resolved = parseResolvedStudioLook(await apiClient.getResolvedStudioLook())
  if (resolved === null) throw new Error(RESOLVED_STUDIO_LOOK_REFUSED)
  return resolved
}

export function useResolvedStudioLook() {
  const applies = useStudioLookApplies()
  const workspaceId = useWorkspaceOptional()?.workspace?.id ?? null
  return useQuery<ResolvedStudioLook>({
    queryKey: resolvedStudioLookQueryKey(workspaceId),
    queryFn: fetchResolvedStudioLook,
    enabled: applies && workspaceId !== null,
  })
}
