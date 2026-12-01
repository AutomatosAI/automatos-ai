/**
 * Install-wide model policy hook (PRD-284 US-302).
 *
 * Shares one GET /api/models/policy fetch per page load and degrades cleanly to
 * UNLOCKED_MODEL_POLICY when the endpoint is unavailable (rolling upgrades or
 * isolated tests without QueryClientProvider), matching use-provider-registry.ts.
 */

import { useEffect, useState } from 'react'
import {
  getModelPolicy,
  UNLOCKED_MODEL_POLICY,
  type ModelPolicy,
} from '@/lib/api/model-policy'

let policyPromise: Promise<ModelPolicy> | null = null

/** Fetch once per page load; never throws. */
export function loadModelPolicy(): Promise<ModelPolicy> {
  if (!policyPromise) {
    policyPromise = getModelPolicy()
  }
  return policyPromise
}

/** Test seam: clear the cached policy so the next read fetches again. */
export function resetModelPolicyCache(): void {
  policyPromise = null
}

/** Current install-wide model policy (or `override` when supplied by caller/tests). */
export function useModelPolicy(override?: ModelPolicy): ModelPolicy {
  const [policy, setPolicy] = useState<ModelPolicy>(override ?? UNLOCKED_MODEL_POLICY)

  useEffect(() => {
    if (override) {
      setPolicy(override)
      return
    }
    let cancelled = false
    loadModelPolicy().then((data) => {
      if (!cancelled) setPolicy(data)
    })
    return () => {
      cancelled = true
    }
  }, [override])

  return override ?? policy
}
