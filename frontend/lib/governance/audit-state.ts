/** PRD-313 US-305 — how the workspace's audit log is doing, and a check of it, through apiClient (api/governance_audit.py). */
import { apiClient } from '@/lib/api-client'

export interface AuditState {
  readonly last_seal: { readonly number: number; readonly sealed_at: string; readonly signed: boolean } | null
  /** When the oldest entry that has no seal yet was written. */
  readonly not_sealed_since: string | null
  readonly last_check: { readonly checked_at: string; readonly intact: boolean; readonly signing: boolean; readonly problems: Readonly<Record<string, number>> } | null
  readonly rows_lost: number
  readonly rows_lost_days: number
  readonly holds: number
  readonly waiting: number
  readonly retention_days: number
  /** Not there from a server that has no feed yet. */
  readonly feeds?: readonly AuditFeed[]
}

/** A key that reads the feed for a monitoring system. */
export interface AuditFeed {
  readonly name: string
  readonly read_at: string
  /** Since when there are entries that it has not read, or null when it read them all. */
  readonly more_since: string | null
}

export const AUDIT_STATE_PATH = '/api/v1/governance/audit/state'

export const readAuditState = () => apiClient.get<AuditState>(AUDIT_STATE_PATH)
export const checkAuditLog = () => apiClient.post<{ intact: boolean }>('/api/v1/governance/audit/verify')
