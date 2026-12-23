/**
 * PRD-300 §5.1, §5.2 and §5.12 (US-221): what the browser reads of a module's page message besides what the
 * renderer checks: each of the six record components as the page's own components take it, a Button's action and
 * the event it raises (the four names, and anything else refused), and the page's lock, which a workspace's version
 * never carries.
 */
import { describe, expect, it } from 'vitest'

import type { PageAction } from '@/lib/a2ui/page-action'

import { buttonActionOf, buttonEventOf, lockedOf, recordPartOf, withoutLock } from '../record-parts'
import { EXAMPLE_DOCUMENT } from './page-fixtures'

const action = (name: string, context: Record<string, unknown>, sourceComponentId = 'go'): PageAction => ({
  name,
  context,
  sourceComponentId,
})

const LOCKED = {
  ...EXAMPLE_DOCUMENT,
  createSurface: {
    ...EXAMPLE_DOCUMENT.createSurface,
    metadata: { extensions: { app_automatos_page: { locked: true }, other: { kept: 1 } } },
  },
}

describe('recordPartOf', () => {
  it('reads each of the six record components with the properties it holds', () => {
    const [, counts, list] = EXAMPLE_DOCUMENT.createSurface.components
    expect(recordPartOf(counts)).toEqual(counts)
    expect(recordPartOf(list)).toEqual(list)
    const record = { id: 'one', component: 'Record', type: 'incident', fields: ['summary'] }
    const form = { id: 'form', component: 'RecordForm', type: 'incident', fields: ['summary'], then: 'incident' }
    const timeline = { id: 'events', component: 'Timeline', type: 'note', at: 'at', title: 'text', of: 'incident' }
    const button = { id: 'go', component: 'Button', label: 'Back', action: { event: { name: 'open_page', context: { page: 'incidents' } } } }
    expect([record, form, timeline, button].map(recordPartOf)).toEqual([record, form, timeline, button])
  })

  it('reads no other component, and no record component off its shape', () => {
    expect(recordPartOf({ id: 'title', component: 'Heading', text: 'x' })).toBeNull()
    expect(recordPartOf({ id: 'one', component: 'Record', type: 'In cident', fields: ['summary'] })).toBeNull()
    expect(recordPartOf({ id: 'list', component: 'RecordList', type: 'incident', columns: [] })).toBeNull()
    expect(recordPartOf({ id: 'go', component: 'Button', label: 'Back', open: 'incidents' })).toBeNull()
  })
})

describe('a Button’s action', () => {
  it('reads each of the four events with the one name its context carries', () => {
    const events = [
      { event: { name: 'record_action', context: { action: 'close' } } },
      { event: { name: 'open_page', context: { page: 'new-incident' } } },
      { event: { name: 'open_room', context: { field: 'room' } } },
      { event: { name: 'open_ticket', context: { field: 'ticket' } } },
    ]
    expect(events.map(buttonActionOf)).toEqual(events)
  })

  it.each([
    ['the old action name', 'close'],
    ['an event off the list', { event: { name: 'delete_all', context: { action: 'close' } } }],
    ['a second name in the context', { event: { name: 'open_page', context: { page: 'incident', action: 'close' } } }],
    ['the wrong name in the context', { event: { name: 'open_room', context: { page: 'incident' } } }],
    ['a field name off the grammar', { event: { name: 'open_ticket', context: { field: '../x' } } }],
    ['a page id off the grammar', { event: { name: 'open_page', context: { page: 'new_incident' } } }],
    ['a key beside the event', { event: { name: 'open_page', context: { page: 'incident' } }, functionCall: {} }],
    ['a function call', { functionCall: { call: 'openUrl' } }],
  ])('refuses %s', (_label, value) => {
    expect(buttonActionOf(value)).toBeNull()
  })
})

describe('the event a Button raised', () => {
  it('reads the four events with their one name and the button’s id', () => {
    expect(buttonEventOf(action('record_action', { action: 'close' }, 'close'))).toEqual({ name: 'record_action', value: 'close', buttonId: 'close' })
    expect(buttonEventOf(action('open_page', { page: 'incident' }))).toEqual({ name: 'open_page', value: 'incident', buttonId: 'go' })
    expect(buttonEventOf(action('open_room', { field: 'room' }, 'to_room'))).toEqual({ name: 'open_room', value: 'room', buttonId: 'to_room' })
    expect(buttonEventOf(action('open_ticket', { field: 'ticket' }, 'to_ticket'))).toEqual({
      name: 'open_ticket',
      value: 'ticket',
      buttonId: 'to_ticket',
    })
  })

  it('refuses an unknown event, a context off its shape, and a page or field given as an address', () => {
    expect(buttonEventOf(action('open_url', { url: 'https://example.com' }))).toBeNull()
    expect(buttonEventOf(action('open_page', { page: '/settings' }))).toBeNull()
    expect(buttonEventOf(action('open_page', {}))).toBeNull()
    expect(buttonEventOf(action('record_action', { action: 'close', page: 'incident' }))).toBeNull()
    expect(buttonEventOf(action('open_room', { field: 'https://example.com' }))).toBeNull()
  })
})

describe('the lock', () => {
  it('reads what the page says of its lock', () => {
    expect(lockedOf(LOCKED)).toBe(true)
    expect(lockedOf(EXAMPLE_DOCUMENT)).toBeUndefined()
  })

  it('takes the lock out of a workspace’s version, keeping any other extension, without changing the message given', () => {
    const kept = withoutLock(LOCKED)
    expect(lockedOf(kept)).toBeUndefined()
    expect(kept.createSurface.metadata).toEqual({ extensions: { other: { kept: 1 } } })
    expect(lockedOf(LOCKED)).toBe(true)
    const onlyLock = { ...LOCKED, createSurface: { ...LOCKED.createSurface, metadata: { extensions: { app_automatos_page: { locked: false } } } } }
    expect('metadata' in withoutLock(onlyLock).createSurface).toBe(false)
    expect(withoutLock(EXAMPLE_DOCUMENT)).toBe(EXAMPLE_DOCUMENT)
  })
})
