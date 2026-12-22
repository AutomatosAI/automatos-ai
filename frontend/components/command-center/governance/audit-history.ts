/**
 * PRD-313 US-301 — the address of one thing's history: the audit log on that thing alone. A page that shows a thing
 * links here, and the Audit pane follows the address: Back, Forward and a reload keep the history. The address has no
 * name in it, or a link could put any words on the page.
 */
import { commandCenterHref } from '@/lib/command-center/sections'

/** The Governance pane an address opens. */
export const PANE_PARAM = 'pane'
export const AUDIT_PANE = 'audit'
const KIND = 'resource_type'
const ID = 'resource_id'

/** What the log is narrowed to: its kind and id as the rows hold them. */
export interface AuditThing {
  readonly type: string
  readonly id: string
}

export function auditHistoryHref(type: string, id: string | number): string {
  return commandCenterHref('governance', { [PANE_PARAM]: AUDIT_PANE, [KIND]: type, [ID]: id })
}

/** The Audit pane on `thing`, or on everything. */
export function auditHref(thing: AuditThing | null): string {
  return thing ? auditHistoryHref(thing.type, thing.id) : commandCenterHref('governance', { [PANE_PARAM]: AUDIT_PANE })
}

/** The thing an address names, or null. */
export function thingOfAddress(params: Pick<URLSearchParams, 'get'> | null): AuditThing | null {
  const type = params?.get(KIND)
  const id = params?.get(ID)
  return type && id ? { type, id } : null
}
