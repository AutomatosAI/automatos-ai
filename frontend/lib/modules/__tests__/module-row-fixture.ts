/**
 * PRD-288 Wave 1 — a module's row for the tests, exactly as §9.3 gives it (the example row, switched
 * off). Each test changes what it needs through `overrides`.
 */
import type { ModulePart, ModulePartPage, ModuleRow, ModuleState } from '../types'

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
    allowed: { value: true, reason: null, basis: 'data_only' },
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
    brings: [],
    newer_defaults: [],
    ...overrides,
  }
}

const NOT_ALLOWED_REASON = 'This workspace’s plan does not include this module.'
const NOT_PRESENT_REASON = 'This install does not have this module’s files yet.'

/** A row in each of the five states, with the flags and reasons that state implies. */
export const ROWS_BY_STATE: Readonly<Record<ModuleState, ModuleRow>> = {
  not_allowed: moduleRow({
    state: 'not_allowed',
    allowed: { value: false, reason: NOT_ALLOWED_REASON, basis: null },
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

/**
 * PRD-288 §10.4 — the pages of a built-in `screens` part, as the row gives them: the module's own
 * page and one under it in the menu, and one nested page that is not. The menu fixture's
 * MODULE_PAGES_SECTION is the menu core serves for them.
 */
export const EXAMPLE_PAGES: readonly ModulePartPage[] = [
  { id: 'overview', path: '', label: 'Overview', menu: true, href: '/m/automatos/example' },
  { id: 'incident', path: 'incidents', label: 'Incidents', menu: true, href: '/m/automatos/example/incidents' },
  { id: 'timeline', path: 'incidents/timeline', label: 'Timeline', menu: false, href: '/m/automatos/example/incidents/timeline' },
]

/** The example module's parts with a built-in `screens` part naming EXAMPLE_PAGES. */
export const PARTS_WITH_PAGES: readonly ModulePart[] = [
  { socket: 'records', form: 'data', files: ['records.json'], left_out_for: null, pages: [] },
  { socket: 'screens', form: 'built-in', files: [], left_out_for: null, pages: EXAMPLE_PAGES },
]

/** The example module with built-in pages, in a state's row (on, by default). */
export function rowWithPages(state: ModuleState = 'on', overrides: Partial<ModuleRow> = {}): ModuleRow {
  return { ...ROWS_BY_STATE[state], parts: PARTS_WITH_PAGES, ...overrides }
}
