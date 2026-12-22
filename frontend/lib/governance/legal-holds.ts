/** PRD-313 US-303 — legal holds and how long the audit log is kept, through apiClient (api/legal_holds.py). */
import { apiClient } from '@/lib/api-client'

export interface LegalHold {
  readonly id: string
  readonly covers: 'workspace' | 'person'
  readonly person: string | null
  readonly reason: string
  /** The install's operator placed it: the workspace cannot lift it, nor see on whom or why. */
  readonly by_operator?: boolean
  readonly placed_at: string
  readonly lifted_at: string | null
}

export interface WaitingErasure {
  readonly reference: string
  readonly what: string
  readonly asked_at: string
}

export interface AuditRetention {
  readonly days: number
  readonly install_days: number
  readonly longest_days: number
  readonly own_days: number | null
  readonly reason: string | null
}

export interface LegalHolds {
  readonly holds: readonly LegalHold[]
  readonly waiting: readonly WaitingErasure[]
  readonly retention: AuditRetention
}

export const LEGAL_HOLDS_PATH = '/api/v1/governance/legal-holds'
export const RETENTION_PATH = '/api/v1/governance/retention'

export const readLegalHolds = () => apiClient.get<LegalHolds>(LEGAL_HOLDS_PATH)
export const placeLegalHold = (hold: { person?: string; reason: string }) => apiClient.post<LegalHold>(LEGAL_HOLDS_PATH, hold)
export const liftLegalHold = (id: string) => apiClient.post<LegalHold>(`${LEGAL_HOLDS_PATH}/${id}/lift`)
export const setAuditRetention = (window: { days: number | null; reason?: string }) =>
  apiClient.put<AuditRetention>(RETENTION_PATH, window)
