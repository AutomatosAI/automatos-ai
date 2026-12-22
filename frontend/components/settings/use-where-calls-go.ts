'use client'

/** PRD-285 US-203: the data behind "Where model calls go" (`GET /api/models/where-calls-go`). */
import { useQuery } from '@tanstack/react-query'
import { apiClient, type ApiHttpError } from '@/lib/api-client'

export const WHERE_CALLS_GO_PATH = '/api/models/where-calls-go'
export const WHERE_CALLS_GO_KEY = ['where-calls-go'] as const

export type CallerState = 'on' | 'off' | 'not_set' | 'refused' | 'unreadable'

/** The setting that moves a caller (PRD-315 1.4). */
export interface CallerSetting {
  readonly category: string
  readonly key: string
}

export interface CallerRow {
  key: string
  label: string
  provider: string | null
  provider_label: string | null
  model: string | null
  on_own_server: boolean
  set_by: string
  /** Null when only the server's configuration moves it; a server from before PRD-315 leaves it out. */
  setting?: CallerSetting | null
  state: CallerState
}

export interface WhereCallsGo {
  own_server: { configured: boolean; host: string | null }
  callers: CallerRow[]
}

/**
 * One read; a refusal (such as a 403) is not retried, and its `detail` is the error's message.
 * The route answers only the local edition or a system admin; anyone else gets a 403.
 */
export function useWhereCallsGo() {
  return useQuery<WhereCallsGo, ApiHttpError>({
    queryKey: WHERE_CALLS_GO_KEY,
    queryFn: () => apiClient.get<WhereCallsGo>(WHERE_CALLS_GO_PATH),
    retry: false,
  })
}
