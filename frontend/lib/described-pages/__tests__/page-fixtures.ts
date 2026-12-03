/**
 * PRD-288 §11.1, §11.4 and §11.6 — the server's answers for the described page tests: §11.1's example
 * types (with one boolean field added, for a yes / no filter), §11.4's example document, and a page answer
 * around a document. The row is lib/modules/__tests__/module-row-fixture.ts's, with a data screens part.
 */
import { MODULE_ID, ROWS_BY_STATE } from '@/lib/modules/__tests__/module-row-fixture'
import type { ModulePart, ModulePartPage, ModuleRow, ModuleState } from '@/lib/modules/types'

import {
  CATALOGUE_ID,
  PAGE_FORMAT,
  type FieldValue,
  type ModulePageAnswer,
  type ModuleRecord,
  type PageComponent,
  type PageDocument,
  type RecordField,
  type RecordsAnswer,
  type RecordTypeView,
} from '../types'

/** §11.4's example document, exactly as the PRD gives it. */
export const EXAMPLE_DOCUMENT = {
  format: 'automatos-page/v1',
  components: [
    { id: 'root', component: 'Stack', children: ['counts', 'open'] },
    {
      id: 'counts',
      component: 'Tiles',
      tiles: [
        { label: 'Open', type: 'incident', where: { status: 'open' } },
        { label: 'All', type: 'incident' },
      ],
    },
    {
      id: 'open',
      component: 'RecordList',
      type: 'incident',
      columns: ['summary', 'severity', 'status'],
      filters: ['severity', 'status'],
      sort: { by: 'opened_on', order: 'desc' },
      open: 'incident',
      create: 'new-incident',
    },
  ],
}

function field(name: string, label: string, type: RecordField['type'], extra: Partial<RecordField> = {}): RecordField {
  return { name, label, type, required: false, sensitive: false, choices: [], of: null, ...extra }
}

export const INCIDENT_FIELDS: readonly RecordField[] = [
  field('summary', 'Summary', 'text', { required: true }),
  field('severity', 'Severity', 'choice', { required: true, choices: ['low', 'medium', 'high'] }),
  field('status', 'Status', 'choice', { required: true, choices: ['open', 'closed'] }),
  field('opened_on', 'Opened', 'date'),
  field('reporter', 'Reporter', 'text', { sensitive: true }),
  field('urgent', 'Urgent', 'boolean'),
  field('cost', 'Cost', 'number'),
]

export const NOTE_FIELDS: readonly RecordField[] = [
  field('incident', 'Incident', 'record', { required: true, of: 'incident' }),
  field('text', 'Note', 'long_text', { required: true }),
  field('at', 'When', 'datetime', { required: true }),
]

export const INCIDENT_TYPE: RecordTypeView = {
  name: 'incident', label: 'Incident', title: 'summary', evidence: false, fields: INCIDENT_FIELDS,
  can_read: true, can_change: true, count: 3,
}

export const NOTE_TYPE: RecordTypeView = {
  name: 'note', label: 'Note', title: 'text', evidence: false, fields: NOTE_FIELDS,
  can_read: true, can_change: true, count: 1,
}

export const RECORDS: RecordsAnswer = {
  module: MODULE_ID,
  types: [INCIDENT_TYPE, NOTE_TYPE],
  actions: [{ name: 'close', label: 'Close', type: 'incident', confirm: 'Close this incident?', can_run: true }],
  writable: true,
  reason: null,
  exported_at: null,
}

/** The records answer with each type's flags changed. */
export function recordsWith(overrides: Partial<RecordsAnswer> = {}, typeOverrides: Partial<RecordTypeView> = {}): RecordsAnswer {
  return { ...RECORDS, types: RECORDS.types.map((type) => ({ ...type, ...typeOverrides })), ...overrides }
}

export const STAMP = '2026-12-03T10:00:00+00:00'

export function moduleRecord(id: string, data: Record<string, FieldValue>, overrides: Partial<ModuleRecord> = {}): ModuleRecord {
  return { id, type: 'incident', data, withheld: [], created_at: STAMP, updated_at: STAMP, ...overrides }
}

/** Record ids are UUIDs, as the server makes them and as an address must name them. */
export const RECORD_ONE = '0b6c6f2e-1d2a-4c3b-9f10-00000000a001'
export const RECORD_TWO = '0b6c6f2e-1d2a-4c3b-9f10-00000000a002'

export const INCIDENT_ONE = moduleRecord(RECORD_ONE, { summary: 'Disk full', severity: 'high', status: 'open', opened_on: '2026-12-01' })
export const INCIDENT_TWO = moduleRecord(RECORD_TWO, { summary: 'Slow login', severity: 'low', status: 'closed' })

/** A document of components under one Stack root. */
export function documentOf(...components: readonly PageComponent[]): PageDocument {
  const root: PageComponent = { id: 'root', component: 'Stack', children: components.map((component) => component.id) }
  return { format: PAGE_FORMAT, components: [root, ...components] }
}

export const DESCRIBED_PAGES: readonly ModulePartPage[] = [
  { id: 'incidents', path: 'incidents', label: 'Incidents', menu: true, href: '/m/automatos/example/incidents', document: 'pages/incidents.json' },
  { id: 'incident', path: 'incident', label: 'Incident', menu: false, href: '/m/automatos/example/incident', document: 'pages/incident.json' },
  { id: 'new-incident', path: 'incidents/new', label: 'New incident', menu: false, href: '/m/automatos/example/incidents/new', document: 'pages/new-incident.json' },
]

export const DESCRIBED_PARTS: readonly ModulePart[] = [
  { socket: 'records', form: 'data', files: ['records.json'], left_out_for: null, pages: [] },
  { socket: 'screens', form: 'data', files: DESCRIBED_PAGES.map((page) => page.document as string), left_out_for: null, pages: DESCRIBED_PAGES },
]

/** The example module with described pages, in a state's row (on, by default). */
export function rowWithDescribedPages(state: ModuleState = 'on'): ModuleRow {
  return { ...ROWS_BY_STATE[state], parts: DESCRIBED_PARTS }
}

/** The page answer of §11.6 around `document`, for the page `pageId`. */
export function pageAnswer(document: PageDocument, pageId = 'incidents', overrides: Partial<ModulePageAnswer> = {}): ModulePageAnswer {
  const page = DESCRIBED_PAGES.find((candidate) => candidate.id === pageId) ?? DESCRIBED_PAGES[0]
  return {
    module: MODULE_ID,
    page: { id: page.id, path: page.path, label: page.label, href: page.href },
    document,
    source: 'default',
    locked: false,
    can_change: true,
    needs_approval: false,
    default_digest: 'a'.repeat(64),
    newer_default: false,
    stale: null,
    waiting: null,
    catalogue: CATALOGUE_ID,
    ...overrides,
  }
}
