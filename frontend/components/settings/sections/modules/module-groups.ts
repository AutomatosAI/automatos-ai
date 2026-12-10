/**
 * PRD-293 US-406 — the pure rules of Settings → Modules: which card a module is listed in, the one line under
 * its name, whether it keeps records, and which module the address opens.
 */
import {
  falseReasons,
  installRequestedSentence,
  packsWaitingCredentialSentence,
  scopesChanged,
  SCOPES_CHANGED,
} from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'

import { MODULE_GROUPS } from './copy'
import type { ModuleGroupWords } from './copy'

export interface ModuleGroup {
  readonly words: ModuleGroupWords
  readonly rows: readonly ModuleRow[]
}

/** The list's cards, in order, each with its modules in the server's order; a card with none is left out. */
export function groupsOf(rows: readonly ModuleRow[]): readonly ModuleGroup[] {
  return MODULE_GROUPS
    .map((words) => ({ words, rows: rows.filter((row) => words.states.includes(row.state)) }))
    .filter((group) => group.rows.length > 0)
}

/**
 * The line under a module's name in the list: what needs attention first (its key's access changed, an install
 * request is open, the reason it cannot be used here), else who publishes it.
 */
export function rowLine(row: ModuleRow): string {
  if (scopesChanged(row)) return SCOPES_CHANGED
  const waitingPacks = packsWaitingCredentialSentence(row.packs_waiting_credential)
  if (waitingPacks) return waitingPacks
  if (row.install_request) return installRequestedSentence(row.install_request)
  return falseReasons(row)[0] ?? row.publisher
}

const RECORDS_SOCKET = 'records'

/** True when the module has a part with the `records` socket. */
export function keepsRecords(row: ModuleRow): boolean {
  return row.parts.some((part) => part.socket === RECORDS_SOCKET)
}

/** The module the address opens in place, or null for the list (no `open`, or a module this install lacks). */
export function openedRow(rows: readonly ModuleRow[], openId: string | null): ModuleRow | null {
  if (!openId) return null
  return rows.find((row) => row.id === openId) ?? null
}

const IN_USE_STATES: ReadonlySet<ModuleRow['state']> = new Set(['on', 'read_only'])

/** How many of the modules are on in this workspace: their word is On or Read-only. */
export function countOn(rows: readonly ModuleRow[]): number {
  return rows.filter((row) => IN_USE_STATES.has(row.state)).length
}
