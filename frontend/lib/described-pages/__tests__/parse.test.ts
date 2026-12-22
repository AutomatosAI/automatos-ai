/**
 * PRD-288 §11.3 and §11.6: the answers a described page reads, checked where they enter the browser
 * (lib/described-pages/parse.ts). Since PRD-300 Wave 2 (US-221) a page answer's document is one A2UI message on
 * core's catalogue: the answer is read only as far as the browser reads it (the message's envelope, each
 * component's id and name), and a message in any other form, or on another catalogue, refuses the whole answer.
 * What each component may hold is the catalogue's to check when the page is drawn
 * (lib/a2ui/__tests__/module-page-catalog.test.ts): half a page is never drawn.
 */
import { describe, expect, it } from 'vitest'

import { PAGES_CATALOG_ID } from '@/lib/a2ui/catalog-id'

import {
  parseComparison,
  parseCount,
  parseExportPage,
  parsePageAnswer,
  parseRecord,
  parseRecordsAnswer,
  parseRecordsPage,
} from '../parse'
import { EXAMPLE_DOCUMENT, INCIDENT_ONE, OLD_FORMAT_DOCUMENT, RECORDS, pageAnswer } from './page-fixtures'

type Json = Record<string, unknown>

/** A JSON copy of a value, as it arrives over the wire. */
function wire<T>(value: T): Json {
  return JSON.parse(JSON.stringify(value)) as Json
}

describe('the page answer (§11.6)', () => {
  const answer = pageAnswer(EXAMPLE_DOCUMENT)
  const surface = wire(EXAMPLE_DOCUMENT.createSurface)

  it('reads a page answer as served, its document one A2UI message', () => {
    expect(parsePageAnswer(wire(answer))).toEqual(answer)
    const locked = {
      ...EXAMPLE_DOCUMENT,
      createSurface: { ...EXAMPLE_DOCUMENT.createSurface, metadata: { extensions: { app_automatos_page: { locked: true } } } },
    }
    expect(parsePageAnswer(wire({ ...answer, document: locked, locked: true }))?.document).toEqual(locked)
    const waiting = { ...answer, waiting: { version: 'v-2', by_you: false, created_at: '2026-12-03T10:00:00Z', note: null } }
    expect(parsePageAnswer(wire(waiting))).toEqual(waiting)
  })

  it('refuses the whole answer for a document in the old format, in another form or on another catalogue', () => {
    expect(parsePageAnswer({ ...wire(answer), document: wire(OLD_FORMAT_DOCUMENT) })).toBeNull()
    expect(parsePageAnswer({ ...wire(answer), document: { version: '0.9', createSurface: surface } })).toBeNull()
    expect(parsePageAnswer({ ...wire(answer), document: { version: '1.0', createSurface: { ...surface, script: 'x' } } })).toBeNull()
    expect(parsePageAnswer({ ...wire(answer), document: { version: '1.0', createSurface: { ...surface, catalogId: `${PAGES_CATALOG_ID}x` } } })).toBeNull()
    expect(parsePageAnswer({ ...wire(answer), document: { version: '1.0', createSurface: { ...surface, components: [{ id: 'root' }] } } })).toBeNull()
    expect(parsePageAnswer({ ...wire(answer), document: null })).toBeNull()
  })

  it('refuses the whole answer for a document with data or feeds, which only a dashboard has', () => {
    expect(parsePageAnswer({ ...wire(answer), document: { version: '1.0', createSurface: { ...surface, dataModel: {} } } })).toBeNull()
    const feeds = { ...surface, metadata: { extensions: { app_automatos_feeds: {} } } }
    expect(parsePageAnswer({ ...wire(answer), document: { version: '1.0', createSurface: feeds } })).toBeNull()
  })

  it('refuses the whole answer for another catalogue or a wrong field', () => {
    expect(parsePageAnswer({ ...wire(answer), catalogue: `${PAGES_CATALOG_ID}x` })).toBeNull()
    expect(parsePageAnswer({ ...wire(answer), catalogue: 'automatos-catalogue/v1' })).toBeNull()
    expect(parsePageAnswer({ ...wire(answer), source: 'theirs' })).toBeNull()
    expect(parsePageAnswer({ ...wire(answer), can_change: 'yes' })).toBeNull()
    expect(parsePageAnswer({ ...wire(answer), waiting: { version: 'v-2' } })).toBeNull()
    expect(parsePageAnswer({ ...wire(answer), page: { id: 'incidents' } })).toBeNull()
  })
})

describe('the records answers (§11.3)', () => {
  it('reads the types and actions as served, a field with no label showing its name', () => {
    expect(parseRecordsAnswer(wire(RECORDS))).toEqual(RECORDS)
    const served = wire(RECORDS)
    const actions = served.actions as Json[]
    const withSet = { ...served, actions: [{ ...actions[0], set: { status: 'closed', urgent: false } }] }
    expect(parseRecordsAnswer(withSet)?.actions[0].set).toEqual({ status: 'closed', urgent: false })
    expect(parseRecordsAnswer({ ...served, actions: [{ ...actions[0], set: { status: { nested: true } } }] })).toBeNull()
    const types = served.types as Json[]
    const unlabelled = { ...served, types: [{ ...types[0], fields: [{ name: 'summary', type: 'text', required: true }] }] }
    expect(parseRecordsAnswer(unlabelled)?.types[0].fields[0]).toEqual({
      name: 'summary', label: 'summary', type: 'text', required: true, sensitive: false, choices: [], of: null,
    })
  })

  it('refuses a type, a field or an action whose name is off §11.1’s grammar', () => {
    const served = wire(RECORDS)
    const types = served.types as Json[]
    const actions = served.actions as Json[]
    expect(parseRecordsAnswer({ ...served, types: [{ ...types[0], name: '..' }] })).toBeNull()
    expect(parseRecordsAnswer({ ...served, types: [{ ...types[0], fields: [{ name: 'Sum-mary', type: 'text' }] }] })).toBeNull()
    expect(parseRecordsAnswer({ ...served, types: [{ ...types[0], fields: [{ name: 'parent', type: 'record', of: '../x' }] }] })).toBeNull()
    expect(parseRecordsAnswer({ ...served, actions: [{ ...actions[0], name: '.' }] })).toBeNull()
    expect(parseRecordsAnswer({ ...served, actions: [{ ...actions[0], type: 'In cident' }] })).toBeNull()
  })

  it('refuses a field of a type it does not know, and a count that is not a number or null', () => {
    const served = wire(RECORDS)
    const types = served.types as Json[]
    expect(parseRecordsAnswer({ ...served, types: [{ ...types[0], fields: [{ name: 'x', type: 'html' }] }] })).toBeNull()
    expect(parseRecordsAnswer({ ...served, types: [{ ...types[0], count: '3' }] })).toBeNull()
    expect(parseRecordsAnswer({ ...served, writable: 'yes' })).toBeNull()
  })

  it('reads a record, a page of records and a count, and refuses a value that is not a field value', () => {
    expect(parseRecord(wire(INCIDENT_ONE))).toEqual(INCIDENT_ONE)
    expect(parseRecordsPage({ records: [wire(INCIDENT_ONE)], next_cursor: 'c-2' })).toEqual({ records: [INCIDENT_ONE], next_cursor: 'c-2' })
    expect(parseRecordsPage({ records: [{ ...wire(INCIDENT_ONE), data: { summary: { nested: true } } }], next_cursor: null })).toBeNull()
    expect(parseCount({ count: 4 })).toBe(4)
    expect(parseCount({ count: '4' })).toBeNull()
  })

  it('reads a comparison and an export page, and refuses a change it does not know', () => {
    const side = { name: 'The module’s default', document: wire(EXAMPLE_DOCUMENT) }
    const comparison = { left: side, right: side, changes: [{ component: 'open', change: 'changed', props: ['columns'] }] }
    expect(parseComparison(comparison)).toEqual(comparison)
    expect(parseComparison({ ...comparison, left: { ...side, document: wire(OLD_FORMAT_DOCUMENT) } })).toBeNull()
    const withData = { version: '1.0', createSurface: { ...wire(EXAMPLE_DOCUMENT.createSurface), dataModel: {} } }
    expect(parseComparison({ ...comparison, right: { ...side, document: withData } })).toBeNull()
    expect(parseComparison({ ...comparison, changes: [{ component: 'open', change: 'moved', props: [] }] })).toBeNull()
    const exported = { module: 'automatos.example', version: '0.1.0', exported_at: '2026-12-03T10:00:00Z', types: [], records: { incident: [wire(INCIDENT_ONE)] }, next_cursor: null }
    expect(parseExportPage(exported)).toEqual({ ...exported, records: { incident: [INCIDENT_ONE] } })
    expect(parseExportPage({ ...exported, records: { incident: [{ id: 1 }] } })).toBeNull()
  })
})
