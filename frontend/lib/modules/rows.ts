/**
 * PRD-288 Wave 1 — reading the module host's answers at the boundary.
 *
 * The server answers the list as `{ modules: [row, ...] }` and one module as the row itself.
 * Anything else is refused with a clear message instead of drawing a broken screen.
 */
import type { ModuleRow } from './types'

export const UNREADABLE_MODULES = 'The list of modules could not be read. Try again.'
export const UNREADABLE_MODULE = 'This module could not be read. Try again.'

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** A value that carries the fields every row has; the rest are the server's to keep. */
export function isModuleRow(value: unknown): value is ModuleRow {
  return (
    isRecord(value) &&
    typeof value.id === 'string' &&
    typeof value.name === 'string' &&
    typeof value.state === 'string' &&
    Array.isArray(value.scopes) &&
    Array.isArray(value.parts)
  )
}

export interface ModulesCatalog {
  readonly modules: ModuleRow[]
  readonly agentMaxModules?: number
}

/** The rows of `GET /api/modules`. */
export function modulesOf(answer: unknown): ModuleRow[] {
  const rows = isRecord(answer) ? answer.modules : undefined
  if (!Array.isArray(rows) || !rows.every(isModuleRow)) throw new Error(UNREADABLE_MODULES)
  return rows
}

/** The rows and configured per-agent module limit of `GET /api/modules` (PRD-297 US-101). */
export function modulesCatalogOf(answer: unknown): ModulesCatalog {
  const modules = modulesOf(answer)
  const rawLimit = isRecord(answer) ? answer.agent_max_modules : undefined
  const agentMaxModules =
    typeof rawLimit === 'number' && Number.isInteger(rawLimit) && rawLimit >= 0 ? rawLimit : undefined
  return { modules, agentMaxModules }
}

/** The row of `GET /api/modules/{id}`. */
export function moduleOf(answer: unknown): ModuleRow {
  if (isModuleRow(answer)) return answer
  throw new Error(UNREADABLE_MODULE)
}
