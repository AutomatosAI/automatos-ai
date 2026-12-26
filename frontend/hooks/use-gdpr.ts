/**
 * GDPR self-service hooks — PRD-196 S7 (P2-15, governance I.4).
 *
 * The ws-admin buttons the GDPR API already guards: export the bundle,
 * erase a data subject (with the honest gaps + untagged-history report), and
 * erase the whole workspace (the API enforces the typed confirmation echo).
 */

import { useMutation, useQueryClient } from '@tanstack/react-query'
import { apiClient } from '@/lib/api-client'
import type { GdprSubjectErasureResult, GdprWorkspaceErasureResult } from '@/lib/api-client'
import { LEGAL_HOLDS_PATH } from '@/lib/governance/legal-holds'
import { useStepUp } from '@/lib/theme-host/api'

export function useGdprEraseSubject() {
  const client = useQueryClient()
  const eraseSubject = useStepUp((subjectId: string) => apiClient.eraseGdprSubject(subjectId))
  return useMutation<GdprSubjectErasureResult, Error, string>({
    mutationFn: (subjectId) => eraseSubject(subjectId),
    // A hold may keep them: the list of what waits then has one more (PRD-313 US-303).
    onSuccess: () => client.invalidateQueries({ queryKey: [LEGAL_HOLDS_PATH] }),
  })
}

export function useGdprEraseWorkspace() {
  const eraseWorkspace = useStepUp((confirmWorkspaceId: string) => apiClient.eraseGdprWorkspace(confirmWorkspaceId))
  return useMutation<GdprWorkspaceErasureResult, Error, string>({
    mutationFn: (confirmWorkspaceId) => eraseWorkspace(confirmWorkspaceId),
  })
}
