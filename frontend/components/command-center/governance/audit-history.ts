/**
 * PRD-313 US-301 — the address of one thing's history: the audit log on that thing alone. A page that shows a thing
 * links here, and the Audit pane reads the thing back from the address.
 */
import { commandCenterHref } from '@/lib/command-center/sections'

/** The Governance pane an address opens. */
export const PANE_PARAM = 'pane'
export const AUDIT_PANE = 'audit'
const KIND = 'resource_type'
const ID = 'resource_id'
const NAME = 'resource_name'

/** What the log is narrowed to: its kind and id as the rows hold them, and its name for people. */
export interface AuditThing {
  readonly type: string
  readonly id: string
  readonly name: string | null
}

export function auditHistoryHref(type: string, id: string | number, name?: string | null): string {
  return commandCenterHref('governance', { [PANE_PARAM]: AUDIT_PANE, [KIND]: type, [ID]: id, [NAME]: name })
}

/** The thing an address names, or null. */
export function thingOfAddress(params: Pick<URLSearchParams, 'get'> | null): AuditThing | null {
  const type = params?.get(KIND)
  const id = params?.get(ID)
  return type && id ? { type, id, name: params?.get(NAME) ?? null } : null
}
