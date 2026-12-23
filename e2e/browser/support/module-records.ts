import { expect, type APIRequestContext } from '@playwright/test'
import { newLaneModule, sha256Of, type LaneModule } from './modules'

// PRD-288 Wave 3 (§11.1, §11.4, §11.5): a throwaway module that keeps records and ships described pages.
//
// It is the Wave 2 data-only module (support/modules.ts newLaneModule: the id, the envelope, the version)
// with two data parts in place of its one empty `records` part:
//
//   records  one file, one `incident` type (summary, severity, status) and one action, `close`
//   screens  four pages: `incidents` (the list, in the menu), `incident` (one record) and `new-incident`
//            (the form), each in the old page format (`automatos-page/v1`), which the server converts to
//            A2UI when it reads them, so the spec proves an old package's pages still draw; and
//            `at-a-glance`, in A2UI form (one A2UI 1.0 createSurface message on core's catalogue,
//            PRD-300 US-221), so the spec proves a page shipped that way draws too
//
// Each file's sha256 is computed from its exact text (sha256Of), as the Wave 2 helper does. The package is
// added, switched on and removed with the helpers of support/modules.ts; this file adds the package's
// content, the labels and values the spec types, and the clean-up of the module's records.

const BACKEND_URL = process.env.E2E_BACKEND_URL ?? 'http://localhost:8000'
const MODULES_URL = `${BACKEND_URL}/api/modules`

const RECORDS_SOCKET = 'records'
const SCREENS_SOCKET = 'screens'
const DATA_FORM = 'data'
const RECORDS_FORMAT = 'automatos-records/v1'
const PAGE_FORMAT = 'automatos-page/v1'
const JSON_INDENT = 2
/** Core's A2UI catalogue, by the id the server gives it, and the protocol version a page message speaks. */
const PAGES_CATALOG_ID = 'https://automatos.app/a2ui/catalogs/pages/v1/catalog.json'
const A2UI_VERSION = '1.0'
/** A module page's surface id: `module_<namespace>_<slug>__<page id>`, each hyphen an underscore (the server's). */
const SURFACE_PREFIX = 'module_'
const PAGE_SEPARATOR = '__'
const MODULE_ID_SEPARATOR = '.'

/** The type, its fields and their values (§11.1). */
export const INCIDENT_TYPE = 'incident'
export const INCIDENT_LABEL = 'Incident'
const SUMMARY_FIELD = 'summary'
const SEVERITY_FIELD = 'severity'
const STATUS_FIELD = 'status'
export const SUMMARY_LABEL = 'Summary'
export const SEVERITY_LABEL = 'Severity'
export const STATUS_LABEL = 'Status'
export const SEVERITIES: readonly string[] = ['low', 'medium', 'high']
export const STATUS_OPEN = 'open'
export const STATUS_CLOSED = 'closed'
const CLOSE_ACTION = 'close'
export const CLOSE_LABEL = 'Close'
const CLOSE_CONFIRM = 'Close this incident?'
const READ_KEY = 'read'
const MANAGE_KEY = 'manage'

/** The pages (§11.5): ids, paths and labels. */
export const LIST_PAGE_ID = 'incidents'
export const RECORD_PAGE_ID = 'incident'
export const FORM_PAGE_ID = 'new-incident'
const LIST_PAGE_LABEL = 'Incidents'
const RECORD_PAGE_PATH = 'incident'
const FORM_PAGE_PATH = 'new'
/** The page shipped in A2UI form: its id, path, label, and the ids and words the spec reads on it. */
const GLANCE_PAGE_ID = 'at-a-glance'
export const GLANCE_PAGE_PATH = 'glance'
const GLANCE_PAGE_LABEL = 'At a glance'
export const GLANCE_TITLE_ID = 'glance_title'
export const GLANCE_TITLE = 'Incidents at a glance'
export const GLANCE_COUNTS_ID = 'glance_counts'

/** The component ids the documents use (the spec reads `dp-<id>` and `dp-tile-<id>-<index>`). */
export const COUNTS_ID = 'counts'
export const LIST_ID = 'list'
export const RECORD_ID = 'record'
const ROOT_ID = 'root'
const FORM_ID = 'form'
const CLOSE_BUTTON_ID = 'close'
/** The order of the list page's tiles. */
export const TILE_ALL = 0
export const TILE_OPEN = 1

const INCIDENT_FIELDS = [SUMMARY_FIELD, SEVERITY_FIELD, STATUS_FIELD]

/** The statuses the export call of the clean-up may answer when a half-run test left the module absent or the data unexportable. */
const TOLERATED_EXPORT_REFUSALS: readonly number[] = [404, 409]
/** The only status the delete call may answer without failing the clean-up: the module is not there. A 409 would hide records left behind. */
const MODULE_ABSENT = 404

interface PageEntry {
  readonly id: string
  readonly path: string
  readonly label: string
  readonly menu: boolean
  readonly document: string
}

/** The records document of §11.1, cut down to the one type and the one action. */
function recordsDocument(): Record<string, unknown> {
  return {
    format: RECORDS_FORMAT,
    types: [
      {
        name: INCIDENT_TYPE,
        label: INCIDENT_LABEL,
        title: SUMMARY_FIELD,
        keys: { read: READ_KEY, change: MANAGE_KEY },
        fields: [
          { name: SUMMARY_FIELD, label: SUMMARY_LABEL, type: 'text', required: true },
          { name: SEVERITY_FIELD, label: SEVERITY_LABEL, type: 'choice', choices: SEVERITIES, required: true },
          { name: STATUS_FIELD, label: STATUS_LABEL, type: 'choice', choices: [STATUS_OPEN, STATUS_CLOSED], required: true },
        ],
      },
    ],
    actions: [
      { name: CLOSE_ACTION, label: CLOSE_LABEL, type: INCIDENT_TYPE, set: { [STATUS_FIELD]: STATUS_CLOSED }, confirm: CLOSE_CONFIRM },
    ],
  }
}

/** The list page: two tiles (all incidents, open incidents) above the table. */
function listDocument(): Record<string, unknown> {
  return {
    format: PAGE_FORMAT,
    components: [
      { id: ROOT_ID, component: 'Stack', children: [COUNTS_ID, LIST_ID] },
      {
        id: COUNTS_ID,
        component: 'Tiles',
        tiles: [
          { label: 'All incidents', type: INCIDENT_TYPE },
          { label: 'Open incidents', type: INCIDENT_TYPE, where: { [STATUS_FIELD]: STATUS_OPEN } },
        ],
      },
      {
        id: LIST_ID,
        component: 'RecordList',
        type: INCIDENT_TYPE,
        columns: [SEVERITY_FIELD, STATUS_FIELD],
        filters: [STATUS_FIELD],
        open: RECORD_PAGE_ID,
        create: FORM_PAGE_ID,
      },
    ],
  }
}

/** The page of one record: its three fields and a button that runs `close`. */
function recordDocument(): Record<string, unknown> {
  return {
    format: PAGE_FORMAT,
    components: [
      { id: ROOT_ID, component: 'Stack', children: [RECORD_ID, CLOSE_BUTTON_ID] },
      { id: RECORD_ID, component: 'Record', type: INCIDENT_TYPE, fields: INCIDENT_FIELDS },
      { id: CLOSE_BUTTON_ID, component: 'Button', label: CLOSE_LABEL, action: CLOSE_ACTION },
    ],
  }
}

/** The form page: the three fields, then the record's own page. */
function formDocument(): Record<string, unknown> {
  return {
    format: PAGE_FORMAT,
    components: [
      { id: ROOT_ID, component: 'Stack', children: [FORM_ID] },
      { id: FORM_ID, component: 'RecordForm', type: INCIDENT_TYPE, fields: INCIDENT_FIELDS, then: RECORD_PAGE_ID },
    ],
  }
}

/** The surface id the server gives a module's page (services/module_host/page_format.py module_surface_id). */
function surfaceIdOf(moduleId: string, pageId: string): string {
  const separator = moduleId.indexOf(MODULE_ID_SEPARATOR)
  const namespace = moduleId.slice(0, separator)
  const slug = moduleId.slice(separator + 1)
  return `${SURFACE_PREFIX}${namespace}_${slug.replace(/-/g, '_')}${PAGE_SEPARATOR}${pageId.replace(/-/g, '_')}`
}

/** The page shipped in A2UI form: a heading over one count of every incident. */
function glanceDocument(moduleId: string): Record<string, unknown> {
  return {
    version: A2UI_VERSION,
    createSurface: {
      surfaceId: surfaceIdOf(moduleId, GLANCE_PAGE_ID),
      catalogId: PAGES_CATALOG_ID,
      components: [
        { id: ROOT_ID, component: 'Stack', children: [GLANCE_TITLE_ID, GLANCE_COUNTS_ID] },
        { id: GLANCE_TITLE_ID, component: 'Heading', text: GLANCE_TITLE },
        { id: GLANCE_COUNTS_ID, component: 'Tiles', tiles: [{ label: 'All incidents', type: INCIDENT_TYPE }] },
      ],
    },
  }
}

/** A document as the exact text whose sha256 the manifest lists. */
function textOf(document: Record<string, unknown>): string {
  return JSON.stringify(document, null, JSON_INDENT)
}

/**
 * A throwaway module with records and four described pages: the id, names and href of a new Wave 2 lane
 * module, with its manifest's parts, permissions and files replaced.
 */
export function newRecordsLaneModule(): LaneModule {
  const base = newLaneModule()
  const recordsFile = 'records/incidents.json'
  const pageFiles: Readonly<Record<string, string>> = {
    'pages/incidents.json': textOf(listDocument()),
    'pages/incident.json': textOf(recordDocument()),
    'pages/new-incident.json': textOf(formDocument()),
    'pages/at-a-glance.json': textOf(glanceDocument(base.id)),
  }
  const files: Readonly<Record<string, string>> = { [recordsFile]: textOf(recordsDocument()), ...pageFiles }
  const listed = (paths: readonly string[]) => paths.map((path) => ({ path, sha256: sha256Of(files[path]) }))
  const pages: readonly PageEntry[] = [
    { id: LIST_PAGE_ID, path: '', label: LIST_PAGE_LABEL, menu: true, document: 'pages/incidents.json' },
    { id: RECORD_PAGE_ID, path: RECORD_PAGE_PATH, label: INCIDENT_LABEL, menu: false, document: 'pages/incident.json' },
    { id: FORM_PAGE_ID, path: FORM_PAGE_PATH, label: `New ${INCIDENT_LABEL}`, menu: false, document: 'pages/new-incident.json' },
    { id: GLANCE_PAGE_ID, path: GLANCE_PAGE_PATH, label: GLANCE_PAGE_LABEL, menu: false, document: 'pages/at-a-glance.json' },
  ]
  const parts = [
    { socket: RECORDS_SOCKET, form: DATA_FORM, files: listed([recordsFile]) },
    { socket: SCREENS_SOCKET, form: DATA_FORM, files: listed(Object.keys(pageFiles)), pages },
  ]
  const manifest = {
    ...base.manifest,
    module: {
      ...base.manifest.module,
      parts,
      permissions: [`${base.id}:${READ_KEY}`, `${base.id}:${MANAGE_KEY}`],
    },
  }
  return { ...base, manifest, files }
}

/** The route a record write or read goes to, for a response filter: `/api/modules/<id>/records/<type>` plus a tail. */
export function recordsPath(lane: LaneModule, tail = ''): string {
  return `/api/modules/${lane.id}/records/${INCIDENT_TYPE}${tail}`
}

/** The page route, for a response filter: `/api/modules/<id>/pages/<page>` plus a tail. */
export function pagePath(lane: LaneModule, pageId: string, tail = ''): string {
  return `/api/modules/${lane.id}/pages/${pageId}${tail}`
}

/** The page of a module's export that follows `cursor` (the first when null): its next cursor, or null on the last page. */
async function exportedPage(request: APIRequestContext, lane: LaneModule, cursor: string | null): Promise<{ status: number; next: string | null }> {
  const response = await request.post(`${MODULES_URL}/${lane.id}/records-export`, { data: { cursor } })
  if (!response.ok()) return { status: response.status(), next: null }
  const body = (await response.json()) as { readonly next_cursor: string | null }
  return { status: response.status(), next: body.next_cursor ?? null }
}

/**
 * Deletes every record the module holds in the lane's workspace: reads its export to the last page (the
 * route refuses the delete until an export finished), then calls DELETE /records. A module a half-run test
 * left absent, or an export the module's state refuses (404, 409), is not an error here; a delete is only when the module is absent (404).
 */
export async function deleteLaneRecords(request: APIRequestContext, lane: LaneModule): Promise<void> {
  let cursor: string | null = null
  do {
    const page = await exportedPage(request, lane, cursor)
    if (TOLERATED_EXPORT_REFUSALS.includes(page.status)) return
    expect(page.status, `POST /api/modules/${lane.id}/records-export answered ${page.status}`).toBe(200)
    cursor = page.next
  } while (cursor !== null)
  const response = await request.delete(`${MODULES_URL}/${lane.id}/records`)
  if (response.status() === MODULE_ABSENT) return
  expect(response.ok(), `DELETE /api/modules/${lane.id}/records answered ${response.status()}: ${await response.text()}`).toBe(true)
}
