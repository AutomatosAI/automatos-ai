/**
 * PRD-288 §11.3 and §11.6: the apiClient methods for a module's records and its described pages. Each is
 * a literal `this.request` path under `/api/modules/{id}` (the route-contract check reads only literal first
 * arguments in api-client.ts), with filters on the query string as `where.<field>=<value>`; each reads its
 * answer through lib/described-pages/parse.ts and throws one plain sentence when the answer is off its shape.
 */
import { readFileSync } from 'fs'
import path from 'path'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { apiClient } from '@/lib/api-client'
import {
  DOCUMENT_REFUSED,
  UNREADABLE_COUNT,
  UNREADABLE_RECORD,
  UNREADABLE_RECORDS,
  UNSAFE_PATH_SEGMENT,
} from '@/lib/described-pages/labels'
import {
  EXAMPLE_DOCUMENT,
  INCIDENT_ONE,
  OLD_FORMAT_DOCUMENT,
  RECORDS,
  pageAnswer,
} from '@/lib/described-pages/__tests__/page-fixtures'

const API_CLIENT = path.resolve(__dirname, '..', 'api-client.ts')
const MODULE = 'automatos.example'
const BASE = `/api/modules/${MODULE}`
const RECORD_ID = INCIDENT_ONE.id
const ANSWER = pageAnswer(EXAMPLE_DOCUMENT)

/** A JSON copy of a value, as it arrives over the wire. */
function wire<T>(value: T): unknown {
  return JSON.parse(JSON.stringify(value)) as unknown
}

function answering(value: unknown) {
  return vi.spyOn(apiClient, 'request').mockResolvedValue(value as never)
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe('the records methods (§11.3)', () => {
  it('reads the types, a page with its query, a count with its filters, and one record', async () => {
    const spy = answering(wire(RECORDS))
    await expect(apiClient.getModuleRecordTypes(MODULE)).resolves.toEqual(RECORDS)

    spy.mockResolvedValue(wire({ records: [INCIDENT_ONE], next_cursor: null }) as never)
    await expect(
      apiClient.listModuleRecords(MODULE, 'incident', { limit: 25, cursor: 'c-2', sort: 'opened_on', order: 'desc', where: { status: 'open' } }),
    ).resolves.toEqual({ records: [INCIDENT_ONE], next_cursor: null })

    spy.mockResolvedValue({ count: 2 } as never)
    await expect(apiClient.countModuleRecords(MODULE, 'incident', { status: 'open', urgent: true })).resolves.toBe(2)

    spy.mockResolvedValue(wire(INCIDENT_ONE) as never)
    await expect(apiClient.getModuleRecord(MODULE, 'incident', RECORD_ID)).resolves.toEqual(INCIDENT_ONE)

    expect(spy.mock.calls.map((call) => call[0])).toEqual([
      `${BASE}/records`,
      `${BASE}/records/incident?limit=25&cursor=c-2&sort=opened_on&order=desc&where.status=open`,
      `${BASE}/records/incident/count?where.status=open&where.urgent=true`,
      `${BASE}/records/incident/${RECORD_ID}`,
    ])
  })

  it('makes, changes, deletes and runs an action with the methods and bodies §11.3 names', async () => {
    const spy = answering(wire(INCIDENT_ONE))
    await apiClient.createModuleRecord(MODULE, 'incident', { summary: 'Disk full' })
    await apiClient.changeModuleRecord(MODULE, 'incident', RECORD_ID, { summary: null })
    await apiClient.runModuleRecordAction(MODULE, 'incident', RECORD_ID, 'close')
    spy.mockResolvedValue(null as never)
    await apiClient.deleteModuleRecord(MODULE, 'incident', RECORD_ID)
    expect(spy.mock.calls).toEqual([
      [`${BASE}/records/incident`, { method: 'POST', body: JSON.stringify({ data: { summary: 'Disk full' } }) }],
      [`${BASE}/records/incident/${RECORD_ID}`, { method: 'PATCH', body: JSON.stringify({ data: { summary: null } }) }],
      [`${BASE}/records/incident/${RECORD_ID}/actions/close`, { method: 'POST' }],
      [`${BASE}/records/incident/${RECORD_ID}`, { method: 'DELETE' }],
    ])
  })

  it('exports a page at a time and deletes the module’s records', async () => {
    const exported = { module: MODULE, version: '0.1.0', exported_at: '2026-12-03T10:00:00Z', types: [], records: {}, next_cursor: 'c-2' }
    const spy = answering(exported)
    await expect(apiClient.exportModuleRecords(MODULE)).resolves.toEqual(exported)
    await apiClient.exportModuleRecords(MODULE, 'c-2')
    spy.mockResolvedValue({ deleted: 3, kept: 1 } as never)
    await expect(apiClient.deleteModuleRecords(MODULE)).resolves.toEqual({ deleted: 3, kept: 1 })
    expect(spy.mock.calls).toEqual([
      [`${BASE}/records-export`, { method: 'POST', body: JSON.stringify({ cursor: null }) }],
      [`${BASE}/records-export`, { method: 'POST', body: JSON.stringify({ cursor: 'c-2' }) }],
      [`${BASE}/records`, { method: 'DELETE' }],
    ])
  })

  it('encodes the module, the type and the record as one segment each', async () => {
    const spy = answering(wire(INCIDENT_ONE))
    await apiClient.getModuleRecord('a/b', 'x y', 'r/1')
    expect(spy.mock.calls[0][0]).toBe('/api/modules/a%2Fb/records/x%20y/r%2F1')
  })

  it.each(['', '.', '..'])('refuses %j as a type, a record, an action, a page or a version, and asks nothing', async (value) => {
    const spy = answering(wire(INCIDENT_ONE))
    await expect(apiClient.listModuleRecords(MODULE, value)).rejects.toThrow(UNSAFE_PATH_SEGMENT)
    await expect(apiClient.getModuleRecord(MODULE, 'incident', value)).rejects.toThrow(UNSAFE_PATH_SEGMENT)
    await expect(apiClient.runModuleRecordAction(MODULE, 'incident', RECORD_ID, value)).rejects.toThrow(UNSAFE_PATH_SEGMENT)
    await expect(apiClient.getModulePage(MODULE, value)).rejects.toThrow(UNSAFE_PATH_SEGMENT)
    await expect(apiClient.decideModulePageVersion(MODULE, 'incidents', value, 'approve')).rejects.toThrow(UNSAFE_PATH_SEGMENT)
    expect(spy).not.toHaveBeenCalled()
  })

  it('throws one plain sentence for an answer off its shape', async () => {
    answering({ types: 'nope' })
    await expect(apiClient.getModuleRecordTypes(MODULE)).rejects.toThrow(UNREADABLE_RECORDS)
    await expect(apiClient.getModuleRecord(MODULE, 'incident', RECORD_ID)).rejects.toThrow(UNREADABLE_RECORD)
    await expect(apiClient.countModuleRecords(MODULE, 'incident')).rejects.toThrow(UNREADABLE_COUNT)
  })
})

describe('the page methods (§11.6)', () => {
  it('reads, saves, removes, compares and decides with the paths and bodies §11.6 names', async () => {
    const spy = answering(wire(ANSWER))
    await expect(apiClient.getModulePage(MODULE, 'incidents')).resolves.toEqual(ANSWER)
    await apiClient.saveModulePageVersion(MODULE, 'incidents', ANSWER.document)
    await apiClient.saveModulePageVersion(MODULE, 'incidents', ANSWER.document, 'Fewer columns')
    await apiClient.removeModulePageVersion(MODULE, 'incidents')
    await apiClient.decideModulePageVersion(MODULE, 'incidents', 'v-2', 'approve')
    await apiClient.decideModulePageVersion(MODULE, 'incidents', 'v-2', 'refuse')
    const side = { name: 'Shown', document: wire(EXAMPLE_DOCUMENT) }
    spy.mockResolvedValue({ left: side, right: side, changes: [] } as never)
    await apiClient.compareModulePage(MODULE, 'incidents', 'waiting')
    expect(spy.mock.calls).toEqual([
      [`${BASE}/pages/incidents`],
      [`${BASE}/pages/incidents/version`, { method: 'PUT', body: JSON.stringify({ document: ANSWER.document }) }],
      [`${BASE}/pages/incidents/version`, { method: 'PUT', body: JSON.stringify({ document: ANSWER.document, note: 'Fewer columns' }) }],
      [`${BASE}/pages/incidents/version`, { method: 'DELETE' }],
      [`${BASE}/pages/incidents/versions/v-2/approve`, { method: 'POST' }],
      [`${BASE}/pages/incidents/versions/v-2/refuse`, { method: 'POST' }],
      [`${BASE}/pages/incidents/compare?against=waiting`],
    ])
  })

  it('leaves the lock out of the message it saves (PRD-300 US-221)', async () => {
    const spy = answering(wire(ANSWER))
    const locked = {
      ...ANSWER.document,
      createSurface: { ...ANSWER.document.createSurface, metadata: { extensions: { app_automatos_page: { locked: false } } } },
    }
    await apiClient.saveModulePageVersion(MODULE, 'incidents', locked)
    const sent = JSON.parse((spy.mock.calls[0][1] as { body: string }).body) as { document: { createSurface: Record<string, unknown> } }
    expect('metadata' in sent.document.createSurface).toBe(false)
    expect(sent.document).toEqual(wire(ANSWER.document))
  })

  it('refuses a page whose document is in the old format, or on another catalogue, with the one sentence a page shows', async () => {
    answering({ ...(wire(ANSWER) as Record<string, unknown>), document: wire(OLD_FORMAT_DOCUMENT) })
    await expect(apiClient.getModulePage(MODULE, 'incidents')).rejects.toThrow(DOCUMENT_REFUSED)
    const elsewhere = { ...EXAMPLE_DOCUMENT, createSurface: { ...EXAMPLE_DOCUMENT.createSurface, catalogId: 'https://example.com/catalog.json' } }
    answering({ ...(wire(ANSWER) as Record<string, unknown>), document: wire(elsewhere) })
    await expect(apiClient.getModulePage(MODULE, 'incidents')).rejects.toThrow(DOCUMENT_REFUSED)
  })

  it('names every route as a literal path, never a raw fetch', () => {
    const source = readFileSync(API_CLIENT, 'utf8')
    const start = source.indexOf('  async getModuleRecordTypes(')
    const block = source.slice(start, source.indexOf('\nexport const apiClient', start))
    expect(block).not.toContain('fetch(')
    for (const route of ['/records`', '/records-export', '/count', '/actions/', '/pages/', '/version`', '/compare?against=', '/approve`', '/refuse`']) {
      expect(block, route).toContain(route)
    }
  })
})
