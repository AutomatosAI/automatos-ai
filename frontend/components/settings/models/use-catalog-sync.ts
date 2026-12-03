'use client'

/**
 * PRD-287 R10 and K3 — **Update list**: a system admin refreshes the catalogue of one provider, or of every
 * provider that has a list, through `POST /api/marketplace/llm/sync/{provider}` (system admins only, as the
 * Marketplace's LLMs tab did before it went). Providers are refreshed one after another; a provider whose
 * refresh fails is named with the server's sentence, and the others still run.
 */
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { MODEL_CATALOG_KEY } from '@/components/models/catalog-query'
import { apiClient } from '@/lib/api-client'
import { listNotUpdated, listUpdated } from './models-copy'

export const SYNC_PATH = '/api/marketplace/llm/sync'

export function syncPath(provider: string): string {
  return `${SYNC_PATH}/${encodeURIComponent(provider)}`
}

export interface SyncRequest {
  providers: readonly string[]
  /** Provider → its label, for the words of a failure. */
  labels: Readonly<Record<string, string>>
}

export interface SyncOutcome {
  updated: number
  /** One sentence per provider whose refresh failed: its label and the server's words. */
  failures: string[]
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** Each provider in turn; a failure is kept with its words, never dropped. */
export async function syncProviders({ providers, labels }: SyncRequest): Promise<SyncOutcome> {
  const failures: string[] = []
  for (const provider of providers) {
    try {
      await apiClient.post(syncPath(provider))
    } catch (error) {
      failures.push(`${labels[provider] ?? provider}: ${messageOf(error)}`)
    }
  }
  return { updated: providers.length - failures.length, failures }
}

export function useCatalogSync() {
  const queryClient = useQueryClient()
  return useMutation<SyncOutcome, Error, SyncRequest>({
    mutationFn: syncProviders,
    onSuccess: (outcome) => {
      if (outcome.failures.length > 0) toast.error(listNotUpdated(outcome.failures))
      if (outcome.updated > 0) toast.success(listUpdated(outcome.updated))
    },
    onError: (error) => toast.error(messageOf(error)),
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: [...MODEL_CATALOG_KEY] })
    },
  })
}

/** True while `provider`'s list is being refreshed. */
export function isSyncing(sync: ReturnType<typeof useCatalogSync>, provider: string): boolean {
  return sync.isLoading && Boolean(sync.variables?.providers.includes(provider))
}
