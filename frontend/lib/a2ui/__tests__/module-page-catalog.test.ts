/**
 * PRD-300 §5.2 and §5.14 (US-221): the catalogue a module's page draws with. It holds exactly what
 * orchestrator/services/a2ui_pages/by_kind.py allows on a module's page (all sixteen components; the dashboards'
 * instance keeps its ten), and the library checks every page against it before anything is drawn, with the strict
 * rules every surface uses (no unknown component, no property its entry does not list, no missing root, no orphan,
 * no dangling child).
 *
 * The cases below are the rules the browser's own reader of the old page format held (Wave 3's parse test), now
 * held by the catalogue: each one refuses the whole page.
 */
import { describe, expect, it } from 'vitest'
import type { ReactCatalogComponent } from '@a2ui/react'
import { MessageProcessor, STRICT_VALIDATION } from '@a2ui/web_core'

import { EXAMPLE_DOCUMENT, messageOf } from '@/lib/described-pages/__tests__/page-fixtures'
import type { PageComponent as MessagePart, PageMessage } from '@/lib/dashboards/types'

import { dashboardCatalog } from '../dashboard-catalog'
import { DASHBOARD_COMPONENT_NAMES, MODULE_PAGE_COMPONENT_NAMES } from '../limits'
import { modulePageCatalog } from '../module-page-catalog'
import type { PagesCatalog } from '../catalog'

type Json = Record<string, unknown>

/** How many messages the library refuses when it is given `message` on `catalog`. */
function refusals(message: PageMessage, catalog: PagesCatalog = modulePageCatalog): number {
  const processor = new MessageProcessor<ReactCatalogComponent>([catalog], undefined, { validationConfig: STRICT_VALIDATION })
  const refused = processor.processMessagesWithErrors([message])
  processor.dispose()
  return refused.length
}

const EXAMPLE_PARTS: readonly MessagePart[] = EXAMPLE_DOCUMENT.createSurface.components

/** The example with its components changed by `change`. */
function exampleWith(change: (components: readonly MessagePart[]) => readonly MessagePart[]): PageMessage {
  return messageOf(change(EXAMPLE_PARTS))
}

function withComponent(id: string, change: (component: Json) => Json): PageMessage {
  return exampleWith((components) =>
    components.map((component) => (component.id === id ? { ...change(component), id: component.id, component: component.component } : component)),
  )
}

/** The example with `part` added at the end of root. */
function withPart(part: MessagePart): PageMessage {
  return exampleWith((components) => [
    { id: 'root', component: 'Stack', children: ['counts', 'open', part.id] },
    ...components.filter((component) => component.id !== 'root'),
    part,
  ])
}

const EVERY_COMPONENT: PageMessage = messageOf([
  { id: 'root', component: 'Stack', children: ['row', 'form', 'events', 'go', 'close', 'room', 'ticket', 'figure', 'group'] },
  { id: 'row', component: 'Columns', children: ['title', 'words', 'one', 'counts'] },
  { id: 'title', component: 'Heading', text: 'Incident' },
  { id: 'words', component: 'Text', text: 'What happened.' },
  { id: 'one', component: 'Record', type: 'incident', fields: ['summary'] },
  { id: 'counts', component: 'Tiles', tiles: [{ label: 'All', type: 'incident' }] },
  { id: 'form', component: 'RecordForm', type: 'incident', fields: ['summary'], then: 'incident' },
  { id: 'events', component: 'Timeline', type: 'note', at: 'at', title: 'text', body: 'text', of: 'incident' },
  { id: 'go', component: 'Button', label: 'Back', action: { event: { name: 'open_page', context: { page: 'incidents' } } } },
  { id: 'close', component: 'Button', label: 'Close', action: { event: { name: 'record_action', context: { action: 'close' } } } },
  { id: 'room', component: 'Button', label: 'Room', action: { event: { name: 'open_room', context: { field: 'room' } } } },
  { id: 'ticket', component: 'Button', label: 'Ticket', action: { event: { name: 'open_ticket', context: { field: 'ticket' } } } },
  { id: 'figure', component: 'Stat', label: 'Open', value: 3 },
  { id: 'group', component: 'Section', title: 'This week', children: ['latest', 'closed'] },
  { id: 'latest', component: 'List', label: 'Latest', items: [{ title: 'Door left open', status: 'Open' }], limit: 5, tones: [{ status: 'Open', tone: 'warn' }] },
  { id: 'closed', component: 'Progress', label: 'Closed', value: 6, of: 8, unit: 'incidents' },
])

describe('the module page’s catalogue (US-221)', () => {
  it('holds all sixteen components, in the catalogue’s order; the dashboards’ instance keeps its ten', () => {
    expect([...modulePageCatalog.components.keys()]).toEqual([...MODULE_PAGE_COMPONENT_NAMES])
    expect([...dashboardCatalog.components.keys()]).toEqual([...DASHBOARD_COMPONENT_NAMES])
    expect(modulePageCatalog.id).toBe(dashboardCatalog.id)
  })

  it('draws §11.4’s example and a page holding every component', () => {
    expect(refusals(EXAMPLE_DOCUMENT)).toBe(0)
    expect(refusals(EVERY_COMPONENT)).toBe(0)
  })

  it('counts a heading in characters as the server does: 100 emoji are 100, not 200', () => {
    expect(refusals(withPart({ id: 'title', component: 'Heading', text: '😀'.repeat(100) }))).toBe(0)
    expect(refusals(withPart({ id: 'title', component: 'Heading', text: '😀'.repeat(121) }))).toBeGreaterThan(0)
  })

  it('refuses a record component on the dashboards’ instance', () => {
    expect(refusals(EXAMPLE_DOCUMENT, dashboardCatalog)).toBeGreaterThan(0)
  })

  it.each([
    ['a component the catalogue does not have', exampleWith((components) => components.map((c) => (c.id === 'counts' ? { ...c, component: 'Gauge' } : c)))],
    ['a key the entry does not list', withComponent('open', (c) => ({ ...c, onClick: 'alert(1)' }))],
    ['a key inside a tile', withComponent('counts', (c) => ({ ...c, tiles: [{ label: 'All', type: 'incident', html: '<b>' }] }))],
    ['a key inside a sort', withComponent('open', (c) => ({ ...c, sort: { by: 'opened_on', order: 'desc', nulls: 'last' } }))],
    ['a sort order that is not asc or desc', withComponent('open', (c) => ({ ...c, sort: { by: 'opened_on', order: 'up' } }))],
    ['a where value that is an object', withComponent('open', (c) => ({ ...c, where: { status: { $ne: 'open' } } }))],
    ['a missing required property', withComponent('open', ({ columns: _columns, ...c }) => c)],
    ['too many columns', withComponent('open', (c) => ({ ...c, columns: ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i'] }))],
    ['an empty Stack', withComponent('root', (c) => ({ ...c, children: [] }))],
    [
      'a Section with no title',
      exampleWith((components) => [
        { id: 'root', component: 'Stack', children: ['counts', 'open', 'group'] },
        ...components.filter((component) => component.id !== 'root'),
        { id: 'group', component: 'Section', title: '', children: ['inner'] },
        { id: 'inner', component: 'Text', text: 'Inside.' },
      ]),
    ],
    ['a List item with a key it does not list', withPart({ id: 'latest', component: 'List', label: 'Latest', items: [{ title: 'A', link: 'x' }] })],
    ['a List limit over fifty', withPart({ id: 'latest', component: 'List', label: 'Latest', items: [], limit: 51 })],
    ['a List whose tones bind', withPart({ id: 'latest', component: 'List', label: 'Latest', items: [], tones: { '@path': '/status/words' } })],
    ['a List tone not of the three', withPart({ id: 'latest', component: 'List', label: 'Latest', items: [], tones: [{ status: 'Open', tone: 'red' }] })],
    ['a Progress unit over sixteen characters', withPart({ id: 'closed', component: 'Progress', label: 'Closed', value: 1, of: 2, unit: 'x'.repeat(17) })],
    ['a property of the wrong type', withComponent('open', (c) => ({ ...c, type: 7 }))],
    ['a type name that is a dot segment', withComponent('open', (c) => ({ ...c, type: '..' }))],
    ['a type name with a hyphen', withComponent('open', (c) => ({ ...c, type: 'in-cident' }))],
    ['a column name off the grammar', withComponent('open', (c) => ({ ...c, columns: ['summary', '../x'] }))],
    ['a filter name off the grammar', withComponent('open', (c) => ({ ...c, filters: ['Severity'] }))],
    ['a where field off the grammar', withComponent('counts', (c) => ({ ...c, tiles: [{ label: 'All', type: 'incident', where: { '..': 'x' } }] }))],
    ['a sort field off the grammar', withComponent('open', (c) => ({ ...c, sort: { by: 'opened-on', order: 'desc' } }))],
    ['a page id with an underscore', withComponent('open', (c) => ({ ...c, open: 'new_incident' }))],
    ['a page id that is a dot segment', withComponent('open', (c) => ({ ...c, create: '..' }))],
    ['no root', exampleWith((components) => components.map((c) => (c.id === 'root' ? { ...c, id: 'top' } : c)))],
    ['a child that does not exist', withComponent('root', (c) => ({ ...c, children: ['counts', 'open', 'ghost'] }))],
    ['a component that is nobody’s child', withComponent('root', (c) => ({ ...c, children: ['counts'] }))],
    [
      'a loop beside the tree',
      exampleWith((components) => [
        ...components,
        { id: 'a', component: 'Stack', children: ['b'] },
        { id: 'b', component: 'Stack', children: ['a'] },
      ]),
    ],
    ['a Button whose action is the old action name', withPart({ id: 'both', component: 'Button', label: 'Go', action: 'close' })],
    ['a Button with no action', withPart({ id: 'none', component: 'Button', label: 'Go' })],
    [
      'a Button whose event is not one of the four',
      withPart({ id: 'odd', component: 'Button', label: 'Go', action: { event: { name: 'delete_all', context: {} } } }),
    ],
    [
      'a Button whose context carries a second name',
      withPart({ id: 'two', component: 'Button', label: 'Go', action: { event: { name: 'open_page', context: { page: 'incident', action: 'close' } } } }),
    ],
    [
      'a Button that calls a function',
      withPart({ id: 'call', component: 'Button', label: 'Go', action: { functionCall: { call: 'openUrl', args: { url: 'https://example.com' } } } }),
    ],
  ])('refuses the whole page for %s', (_label, message) => {
    expect(refusals(message)).toBeGreaterThan(0)
  })
})
