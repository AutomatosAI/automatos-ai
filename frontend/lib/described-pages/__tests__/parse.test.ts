/**
 * PRD-288 §11.3, §11.4 and §11.6 — the answers a described page reads, checked where they enter the
 * browser (lib/described-pages/parse.ts). §11.4's example is read as served; a document with a component
 * the catalogue does not have, a key its entry does not list, no `root`, a child that is not there, a
 * component that is a child twice or of nothing, a loop, or any value of the wrong shape refuses the whole
 * answer: half a page is never drawn.
 */
import { describe, expect, it } from 'vitest'

import {
  parseComparison,
  parseCount,
  parseExportPage,
  parsePageAnswer,
  parsePageDocument,
  parseRecord,
  parseRecordsAnswer,
  parseRecordsPage,
} from '../parse'
import { CATALOGUE_ID } from '../types'
import { EXAMPLE_DOCUMENT, INCIDENT_ONE, RECORDS, pageAnswer } from './page-fixtures'

type Json = Record<string, unknown>

/** A JSON copy of a value, as it arrives over the wire. */
function wire<T>(value: T): Json {
  return JSON.parse(JSON.stringify(value)) as Json
}

/** The example document with its components changed by `change`. */
function exampleWith(change: (components: Json[]) => Json[]): Json {
  const document = wire(EXAMPLE_DOCUMENT)
  return { ...document, components: change(document.components as Json[]) }
}

function withComponent(id: string, change: (component: Json) => Json): Json {
  return exampleWith((components) => components.map((component) => (component.id === id ? change(component) : component)))
}

/** A valid tree of `count` components: a root holding 19 texts and a Stack that holds the rest. */
function stackedTexts(count: number): Json {
  const texts = Array.from({ length: count - 2 }, (_, index) => ({ id: `t${index}`, component: 'Text', text: 'x' }))
  const ids = texts.map((text) => text.id)
  return {
    format: 'automatos-page/v1',
    components: [
      { id: 'root', component: 'Stack', children: [...ids.slice(0, 19), 'inner'] },
      { id: 'inner', component: 'Stack', children: ids.slice(19) },
      ...texts,
    ],
  }
}

describe('the page document (§11.4)', () => {
  it('reads §11.4’s example as served', () => {
    expect(parsePageDocument(wire(EXAMPLE_DOCUMENT))).toEqual(EXAMPLE_DOCUMENT)
  })

  it('reads every catalogue entry, a locked flag, and a three-column row', () => {
    const document = {
      format: 'automatos-page/v1',
      locked: true,
      components: [
        { id: 'root', component: 'Stack', children: ['row', 'form', 'events', 'go', 'close'] },
        { id: 'row', component: 'Columns', children: ['title', 'words', 'one'] },
        { id: 'title', component: 'Heading', text: 'Incident' },
        { id: 'words', component: 'Text', text: 'What happened.' },
        { id: 'one', component: 'Record', type: 'incident', fields: ['summary'] },
        { id: 'form', component: 'RecordForm', type: 'incident', fields: ['summary'], then: 'incident' },
        { id: 'events', component: 'Timeline', type: 'note', at: 'at', title: 'text', body: 'text', of: 'incident' },
        { id: 'go', component: 'Button', label: 'Back', open: 'incidents' },
        { id: 'close', component: 'Button', label: 'Close', action: 'close' },
      ],
    }
    expect(parsePageDocument(wire(document))).toEqual(document)
  })

  it('counts a heading in characters as the server does: 100 emoji are 100, not 200', () => {
    const heading = '😀'.repeat(100)
    const document = {
      format: 'automatos-page/v1',
      components: [
        { id: 'root', component: 'Stack', children: ['title'] },
        { id: 'title', component: 'Heading', text: heading },
      ],
    }
    expect(parsePageDocument(wire(document))).toEqual(document)
    const tooLong = { ...document, components: [document.components[0], { id: 'title', component: 'Heading', text: '😀'.repeat(121) }] }
    expect(parsePageDocument(wire(tooLong))).toBeNull()
  })

  it.each([
    ['a component the catalogue does not have', withComponent('counts', (c) => ({ ...c, component: 'Chart' }))],
    ['a key the entry does not list', withComponent('open', (c) => ({ ...c, onClick: 'alert(1)' }))],
    ['a key inside a tile', withComponent('counts', (c) => ({ ...c, tiles: [{ label: 'All', type: 'incident', html: '<b>' }] }))],
    ['a key inside a sort', withComponent('open', (c) => ({ ...c, sort: { by: 'opened_on', order: 'desc', nulls: 'last' } }))],
    ['a sort order that is not asc or desc', withComponent('open', (c) => ({ ...c, sort: { by: 'opened_on', order: 'up' } }))],
    ['a where value that is an object', withComponent('open', (c) => ({ ...c, where: { status: { $ne: 'open' } } }))],
    ['a missing required property', withComponent('open', (c) => ({ ...c, columns: undefined }))],
    ['too many columns', withComponent('open', (c) => ({ ...c, columns: ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i'] }))],
    ['an empty Stack', withComponent('root', (c) => ({ ...c, children: [] }))],
    ['a property of the wrong type', withComponent('open', (c) => ({ ...c, type: 7 }))],
    ['an id off the grammar', withComponent('counts', (c) => ({ ...c, id: 'Counts' }))],
    ['a type name that is a dot segment', withComponent('open', (c) => ({ ...c, type: '..' }))],
    ['a type name with a hyphen', withComponent('open', (c) => ({ ...c, type: 'in-cident' }))],
    ['a column name off the grammar', withComponent('open', (c) => ({ ...c, columns: ['summary', '../x'] }))],
    ['a filter name off the grammar', withComponent('open', (c) => ({ ...c, filters: ['Severity'] }))],
    ['a where field off the grammar', withComponent('counts', (c) => ({ ...c, tiles: [{ label: 'All', type: 'incident', where: { '..': 'x' } }] }))],
    ['a sort field off the grammar', withComponent('open', (c) => ({ ...c, sort: { by: 'opened-on', order: 'desc' } }))],
    ['a page id with an underscore', withComponent('open', (c) => ({ ...c, open: 'new_incident' }))],
    ['a page id that is a dot segment', withComponent('open', (c) => ({ ...c, create: '..' }))],
    ['no root', withComponent('root', (c) => ({ ...c, id: 'top' }))],
    ['a child that does not exist', withComponent('root', (c) => ({ ...c, children: ['counts', 'open', 'ghost'] }))],
    ['a component that is nobody’s child', withComponent('root', (c) => ({ ...c, children: ['counts'] }))],
    ['a component that is a child twice', withComponent('root', (c) => ({ ...c, children: ['counts', 'open', 'open'] }))],
    ['two components with one id', exampleWith((components) => [...components, { id: 'open', component: 'Text', text: 'x' }])],
    ['root named as a child', withComponent('root', (c) => ({ ...c, children: ['counts', 'open', 'root'] }))],
    [
      'a loop beside the tree',
      exampleWith((components) => [
        ...components,
        { id: 'a', component: 'Stack', children: ['b'] },
        { id: 'b', component: 'Stack', children: ['a'] },
      ]),
    ],
    [
      'a Button with both an action and a page',
      exampleWith((components) => [
        { id: 'root', component: 'Stack', children: ['counts', 'open', 'both'] },
        ...components.filter((component) => component.id !== 'root'),
        { id: 'both', component: 'Button', label: 'Go', action: 'close', open: 'incident' },
      ]),
    ],
    [
      'a Button with neither an action nor a page',
      exampleWith((components) => [
        { id: 'root', component: 'Stack', children: ['counts', 'open', 'none'] },
        ...components.filter((component) => component.id !== 'root'),
        { id: 'none', component: 'Button', label: 'Go' },
      ]),
    ],
  ])('refuses the whole document for %s', (_label, document) => {
    expect(parsePageDocument(document)).toBeNull()
  })

  it('refuses another format, a key at the top, a locked flag that is not true or false, and no components', () => {
    expect(parsePageDocument({ ...wire(EXAMPLE_DOCUMENT), format: 'automatos-page/v2' })).toBeNull()
    expect(parsePageDocument({ ...wire(EXAMPLE_DOCUMENT), script: 'x' })).toBeNull()
    expect(parsePageDocument({ ...wire(EXAMPLE_DOCUMENT), locked: 'yes' })).toBeNull()
    expect(parsePageDocument({ format: 'automatos-page/v1', components: [] })).toBeNull()
    expect(parsePageDocument(null)).toBeNull()
  })

  it('reads 40 components and refuses 41', () => {
    expect(parsePageDocument(stackedTexts(40))).not.toBeNull()
    expect(parsePageDocument(stackedTexts(41))).toBeNull()
  })
})

describe('the page answer (§11.6)', () => {
  const answer = pageAnswer(EXAMPLE_DOCUMENT as never)

  it('reads a page answer as served', () => {
    expect(parsePageAnswer(wire(answer))).toEqual(answer)
    const waiting = { ...answer, waiting: { version: 'v-2', by_you: false, created_at: '2026-12-03T10:00:00Z', note: null } }
    expect(parsePageAnswer(wire(waiting))).toEqual(waiting)
  })

  it('refuses the whole answer for a document it cannot draw, another catalogue, or a wrong field', () => {
    expect(parsePageAnswer({ ...wire(answer), document: withComponent('counts', (c) => ({ ...c, component: 'Chart' })) })).toBeNull()
    expect(parsePageAnswer({ ...wire(answer), catalogue: `${CATALOGUE_ID}x` })).toBeNull()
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
    expect(parseComparison({ ...comparison, changes: [{ component: 'open', change: 'moved', props: [] }] })).toBeNull()
    const exported = { module: 'automatos.example', version: '0.1.0', exported_at: '2026-12-03T10:00:00Z', types: [], records: { incident: [wire(INCIDENT_ONE)] }, next_cursor: null }
    expect(parseExportPage(exported)).toEqual({ ...exported, records: { incident: [INCIDENT_ONE] } })
    expect(parseExportPage({ ...exported, records: { incident: [{ id: 1 }] } })).toBeNull()
  })
})
