/**
 * Install-wide model policy hook (PRD-284 US-302).
 *
 * Shares one GET /api/models/policy fetch per workspace while the fetch
 * succeeds, clears the cached promise on transient/auth failure so subsequent
 * mounts retry cleanly, and resets automatically when the active workspace ID
 * changes. Works both inside and outside WorkspaceProvider/QueryClientProvider.
 */

import { useEffect, useState } from 'react'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import {
  fetchModelPolicyResult,
  UNLOCKED_MODEL_POLICY,
  type ModelPolicy,
} from '@/lib/api/model-policy'

let policyPromise: Promise<ModelPolicy> | null = null
let cachedWorkspaceId: string | null | undefined

/**
 * Fetch once per workspace while healthy; never throws. Failed fetches clear
 * `policyPromise` so a pre-auth 401/403 or transient outage is never cached.
 */
export function loadModelPolicy(workspaceId?: string | null): Promise<ModelPolicy> {
  if (workspaceId !== undefined && workspaceId !== cachedWorkspaceId) {
    policyPromise = null
    cachedWorkspaceId = workspaceId
  }
  if (!policyPromise) {
    const pending = fetchModelPolicyResult().then(({ policy, ok }) => {
      if (!ok && policyPromise === pending) {
        policyPromise = null
      }
      return policy
    })
    policyPromise = pending
  }
  return policyPromise
}

/** Test seam / explicit reset: clear the cached policy so the next read fetches again. */
export function resetModelPolicyCache(): void {
  policyPromise = null
  cachedWorkspaceId = undefined
}

/** Current install-wide model policy (or `override` when supplied by caller/tests). */
export function useModelPolicy(override?: ModelPolicy): ModelPolicy {
  const workspaceId = useWorkspaceOptional()?.workspace?.id ?? null
  const [policy, setPolicy] = useState<ModelPolicy>(override ?? UNLOCKED_MODEL_POLICY)

  useEffect(() => {
    if (override) {
      setPolicy(override)
      return
    }
    let cancelled = false
    loadModelPolicy(workspaceId).then((data) => {
      if (!cancelled) setPolicy(data)
    })
    return () => {
      cancelled = true
    }
  }, [override, workspaceId])

  return override ?? policy
}
