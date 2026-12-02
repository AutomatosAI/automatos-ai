/**
 * PRD-288 Wave 1 — a module's row for the tests, exactly as §9.3 gives it (the example row, switched
 * off). Each test changes what it needs through `overrides`.
 */
import type { ModuleRow, ModuleState } from '../types'

export const MODULE_ID = 'automatos.example'

export function moduleRow(overrides: Partial<ModuleRow> = {}): ModuleRow {
  return {
    id: MODULE_ID,
    name: 'Example',
    description: 'One sentence a person reads on the Modules screen.',
    icon: 'box',
    version: '0.1.0',
    publisher: 'Automatos',
    reviewed: true,
    href: '/m/automatos/example',
    state: 'off',
    present: { value: true, reason: null },
    allowed: { value: true, reason: null },
    on: { value: false, reason: 'A workspace owner or admin has not switched it on.' },
    read_only: false,
    visible: false,
    core_version: { needs: '>=0.14.0', known: true },
    needs: { modules: [], optional: [] },
    parts: [{ socket: 'records', form: 'data', files: ['records.json'], left_out_for: null }],
    permissions: ['automatos.example:read', 'automatos.example:manage'],
    scopes: ['tasks:write'],
    key: null,
    install_request: null,
    contact: null,
    ...overrides,
  }
}

const NOT_ALLOWED_REASON = 'This workspace’s plan does not include this module.'
const NOT_PRESENT_REASON = 'This install does not have this module’s files yet.'

/** A row in each of the five states, with the flags and reasons that state implies. */
export const ROWS_BY_STATE: Readonly<Record<ModuleState, ModuleRow>> = {
  not_allowed: moduleRow({
    state: 'not_allowed',
    allowed: { value: false, reason: NOT_ALLOWED_REASON },
  }),
  not_present: moduleRow({
    state: 'not_present',
    present: { value: false, reason: NOT_PRESENT_REASON },
  }),
  off: moduleRow(),
  on: moduleRow({
    state: 'on',
    on: { value: true, reason: null },
    visible: true,
    key: { id: 'key-1', prefix: 'prefix-in-the-test', scopes_match: true },
  }),
  read_only: moduleRow({
    state: 'read_only',
    on: { value: true, reason: null },
    read_only: true,
    visible: true,
  }),
}

export { NOT_ALLOWED_REASON, NOT_PRESENT_REASON }
