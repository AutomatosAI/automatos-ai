/**
 * PRD-288 Wave 3: a small page, the record types it shows and the page answers, for the editor tests. Since PRD-300
 * Wave 2 (US-221) the page is one A2UI message on core's catalogue, as the server answers it.
 */
import { PAGES_CATALOG_ID } from '@/lib/a2ui/catalog-id'
import type { PageComponent as MessagePart, PageMessage } from '@/lib/dashboards/types'
import type {
  ModulePageAnswer,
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

export const SURFACE_ID = 'module_acme_incidents__home'

/** A page message of `components`, as the server answers it. */
export function messageOf(components: readonly MessagePart[]): PageMessage {
  return { version: '1.0', createSurface: { surfaceId: SURFACE_ID, catalogId: PAGES_CATALOG_ID, components } }
}

export const DOCUMENT: PageMessage = messageOf([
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
])

/** The page's parts. */
export function partsOf(message: PageMessage): readonly MessagePart[] {
  return message.createSurface.components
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
    catalogue: PAGES_CATALOG_ID,
    ...overrides,
  }
}
