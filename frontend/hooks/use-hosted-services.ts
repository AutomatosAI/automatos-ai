/**
 * PRD-277 US-704 (D-12) — whether this install calls one of Automatos's hosted services, for a component.
 *
 * `useHostedService(service)` answers `true` (on), `false` (off) or `undefined` (the enterprise answer is
 * still loading, or couldn't be read): a caller shows the service only for `true`. On the local and hosted
 * builds the answer is the build's (lib/hosted-services.ts `editionHostedServices`): no query is mounted, so
 * a component there needs no QueryClientProvider and asks nothing. The enterprise build reads
 * `GET /api/hosted-services` once for every component (one cache), since the operator's settings change only
 * with a restart.
 *
 * `useHostedServiceState(service)` also says whether that answer is still on its way (`pending`), for a caller
 * that must wait for it rather than act on "unknown" (Settings judges its address on it). A read that failed is
 * not pending: the answer stays unknown.
 */
import { useQuery } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import { isEnterprise } from '@/lib/edition-name'
import { editionHostedServices, readHostedServices } from '@/lib/hosted-services'
import type { HostedService, HostedServices } from '@/lib/hosted-services'

export const HOSTED_SERVICES_QUERY_KEY = ['hosted-services'] as const
export const HOSTED_SERVICES_STALE_MS = 5 * 60_000

export interface HostedServiceState {
  /** On, off, or unknown (still loading, or not readable). */
  readonly on: boolean | undefined
  /** The enterprise answer has not landed yet, and has not failed. */
  readonly pending: boolean
}

/** The build's answer (local and hosted): known at once. */
function useBuiltHostedService(service: HostedService): HostedServiceState {
  return { on: editionHostedServices()?.[service], pending: false }
}

/** The enterprise install's answer, read once and shared; unknown while loading or when it can't be read. */
function useAskedHostedService(service: HostedService): HostedServiceState {
  const asked = useQuery<HostedServices>({
    queryKey: HOSTED_SERVICES_QUERY_KEY,
    queryFn: () => readHostedServices(apiClient),
    staleTime: HOSTED_SERVICES_STALE_MS,
    retry: false,
  })
  return { on: asked.data?.[service], pending: asked.isLoading }
}

/** Whether this install calls `service`, and whether that is still being read: picked once for the build. */
export const useHostedServiceState: (service: HostedService) => HostedServiceState =
  isEnterprise ? useAskedHostedService : useBuiltHostedService

/** Whether this install calls `service`: `true`, `false`, or `undefined` while unknown. */
export function useHostedService(service: HostedService): boolean | undefined {
  return useHostedServiceState(service).on
}
