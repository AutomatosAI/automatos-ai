/**
 * PRD-288 Wave 1 — reading the module host's answers at the boundary.
 *
 * §9.3 gives a module's row exactly, but not the envelope of the list and of one module. The list
 * is read as `{ modules: [...] }` (the house shape: `{ installs }`, `{ revocations }`) or as a bare
 * array; one module as the row itself or as `{ module: row }` (the shape switching on answers).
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

/** The rows of `GET /api/modules`. */
export function modulesOf(answer: unknown): ModuleRow[] {
  const rows = Array.isArray(answer) ? answer : isRecord(answer) ? answer.modules : undefined
  if (!Array.isArray(rows) || !rows.every(isModuleRow)) throw new Error(UNREADABLE_MODULES)
  return rows
}

/** The row of `GET /api/modules/{id}`. */
export function moduleOf(answer: unknown): ModuleRow {
  if (isModuleRow(answer)) return answer
  if (isRecord(answer) && isModuleRow(answer.module)) return answer.module
  throw new Error(UNREADABLE_MODULE)
}
