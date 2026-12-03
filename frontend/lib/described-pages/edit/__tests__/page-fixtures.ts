/**
 * PRD-288 Wave 3 — a small page document, the record types it shows and the page answers, for the
 * editor tests. The shapes are lane D's (`lib/described-pages/types.ts`).
 */
import type {
  ModulePageAnswer,
  PageDocument,
  RecordField,
  RecordTypeView,
  RecordsAnswer,
} from '@/lib/described-pages/types'

export const MODULE = 'acme.incidents'

export function deepFreeze<T>(value: T): T {
  if (value !== null && typeof value === 'object' && !Object.isFrozen(value)) {
    Object.freeze(value)
    Object.values(value as Record<string, unknown>).forEach(deepFreeze)
  }
  return value
}

export const DOCUMENT: PageDocument = {
  format: 'automatos-page/v1',
  components: [
    { id: 'root', component: 'Stack', children: ['counts', 'open', 'intro'] },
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
      columns: ['summary', 'severity'],
      filters: ['status'],
      sort: { by: 'opened_on', order: 'desc' },
    },
    { id: 'intro', component: 'Text', text: 'Hello' },
  ],
}

function field(name: string, label: string, type: RecordField['type'], choices: string[] = []): RecordField {
  return { name, label, type, required: false, sensitive: false, choices, of: null }
}

export const INCIDENT: RecordTypeView = {
  name: 'incident',
  label: 'Incident',
  title: 'summary',
  evidence: false,
  can_read: true,
  can_change: true,
  count: 3,
  fields: [
    field('summary', 'Summary', 'text'),
    field('severity', 'Severity', 'choice', ['low', 'high']),
    field('status', 'Status', 'choice', ['open', 'closed']),
    field('opened_on', 'Opened on', 'date'),
    field('resolved', 'Resolved', 'boolean'),
  ],
}

export const RECORDS: RecordsAnswer = {
  module: MODULE,
  types: [INCIDENT],
  actions: [],
  writable: true,
  reason: null,
  exported_at: null,
}

export function pageAnswer(overrides: Partial<ModulePageAnswer> = {}): ModulePageAnswer {
  return {
    module: MODULE,
    page: { id: 'home', path: '', label: 'Incidents', href: '/m/acme/incidents' },
    document: DOCUMENT,
    source: 'default',
    locked: false,
    can_change: true,
    needs_approval: false,
    default_digest: 'abc',
    newer_default: false,
    stale: null,
    waiting: null,
    catalogue: 'automatos-catalogue/v1',
    ...overrides,
  }
}
