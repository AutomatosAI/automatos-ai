/**
 * PRD-288 §11.3 and §11.4 — the pure pieces of a described page: the addresses it links to, the query a
 * list and a timeline send, the query strings the API client appends, and a record's values as shown and
 * as a form sends them.
 */
import { describe, expect, it } from 'vitest'

import { pageHref, pagesById, recordDetailHref, recordIdOf } from '../address'
import { RECORD_LIST_PAGE_SIZE, TIMELINE_LIMIT, recordListQuery, timelineQuery } from '../list-query'
import { recordsSearch, whereSearch } from '../requests'
import type { ComponentOf, RecordActionView } from '../types'
import {
  changedData,
  createData,
  fieldValueOf,
  fromDatetimeLocal,
  initialFormValues,
  isActionAlreadyApplied,
  shownValue,
  toDatetimeLocal,
} from '../values'
import { DESCRIBED_PAGES, INCIDENT_FIELDS, INCIDENT_ONE, INCIDENT_TYPE, NOTE_FIELDS, RECORD_ONE, rowWithDescribedPages } from './page-fixtures'

const LIST: ComponentOf<'RecordList'> = {
  id: 'open',
  component: 'RecordList',
  type: 'incident',
  columns: ['summary', 'severity'],
  filters: ['severity', 'urgent'],
  where: { status: 'open' },
  sort: { by: 'opened_on', order: 'desc' },
}

function fieldNamed(name: string) {
  const field = [...INCIDENT_FIELDS, ...NOTE_FIELDS].find((candidate) => candidate.name === name)
  if (field === undefined) throw new Error(`no field ${name} in the fixture`)
  return field
}

describe('the addresses a page links to', () => {
  const pages = pagesById(rowWithDescribedPages())

  it('gives a page’s href by its id, with the record when one is named', () => {
    expect(pageHref(pages, 'incident')).toBe(DESCRIBED_PAGES[1].href)
    expect(pageHref(pages, 'incident', 'rec 1/2')).toBe(`${DESCRIBED_PAGES[1].href}?record=rec+1%2F2`)
    expect(pageHref(pages, 'incident', null)).toBe(DESCRIBED_PAGES[1].href)
    expect(pageHref(pages, 'nowhere', 'rec-1')).toBeNull()
  })

  it('finds a record detail page href by type id or matching path, else null', () => {
    expect(recordDetailHref(pages, 'incident', RECORD_ONE)).toBe(`${DESCRIBED_PAGES[1].href}?record=${RECORD_ONE}`)
    expect(recordDetailHref(pages, 'service', RECORD_ONE)).toBeNull()
    const byPath = new Map([
      ['service-detail', { id: 'service-detail', path: 'service', label: 'Service', menu: false, href: '/m/automatos/example/service' }],
    ])
    expect(recordDetailHref(byPath, 'service', RECORD_ONE)).toBe(`/m/automatos/example/service?record=${RECORD_ONE}`)
  })

  it('reads the record an address names only when it is a UUID, in any case', () => {
    expect(recordIdOf(new URLSearchParams(`record=${RECORD_ONE}`))).toBe(RECORD_ONE)
    expect(recordIdOf(new URLSearchParams(`record=${RECORD_ONE.toUpperCase()}`))).toBe(RECORD_ONE.toUpperCase())
    expect(recordIdOf(new URLSearchParams(''))).toBeNull()
    expect(recordIdOf(null)).toBeNull()
  })

  it.each(['', '..', '../x', '.', 'incident', `${RECORD_ONE}x`, `x${RECORD_ONE}`, RECORD_ONE.replace(/-/g, '')])(
    'reads %j in the address as no record at all',
    (value) => {
      expect(recordIdOf(new URLSearchParams([['record', value]]))).toBeNull()
    },
  )
})

describe('what a list and a timeline ask for', () => {
  it('asks a list’s first page with its sort, its where and the filters set', () => {
    expect(recordListQuery(LIST, INCIDENT_TYPE, {}, null, null)).toEqual({
      limit: RECORD_LIST_PAGE_SIZE, sort: 'opened_on', order: 'desc', where: { status: 'open' },
    })
    expect(recordListQuery(LIST, INCIDENT_TYPE, { severity: 'high', urgent: 'true' }, 'c-2', null)).toEqual({
      limit: RECORD_LIST_PAGE_SIZE, cursor: 'c-2', sort: 'opened_on', order: 'desc', where: { status: 'open', severity: 'high', urgent: true },
    })
    expect(recordListQuery(LIST, INCIDENT_TYPE, { severity: '', urgent: 'false' }, null, null).where).toEqual({ status: 'open', urgent: false })
  })

  it('adds the addressed record for `of`, and asks a timeline newest first by its `at`', () => {
    const notes: ComponentOf<'RecordList'> = { id: 'notes', component: 'RecordList', type: 'note', columns: ['text'], of: 'incident' }
    expect(recordListQuery(notes, INCIDENT_TYPE, {}, null, 'rec-1')).toEqual({ limit: RECORD_LIST_PAGE_SIZE, where: { incident: 'rec-1' } })
    const timeline: ComponentOf<'Timeline'> = { id: 'events', component: 'Timeline', type: 'note', at: 'at', title: 'text', of: 'incident' }
    expect(timelineQuery(timeline, 'rec-1')).toEqual({ limit: TIMELINE_LIMIT, sort: 'at', order: 'desc', where: { incident: 'rec-1' } })
    expect(timelineQuery({ ...timeline, of: undefined }, null)).toEqual({ limit: TIMELINE_LIMIT, sort: 'at', order: 'desc' })
  })
})

describe('the query strings the API client appends', () => {
  it('puts each filter as where.<field>=<value>, and only what the query sets', () => {
    expect(recordsSearch({ limit: 25, cursor: 'c 2', sort: 'opened_on', order: 'desc', where: { status: 'open', urgent: true } })).toBe(
      '?limit=25&cursor=c+2&sort=opened_on&order=desc&where.status=open&where.urgent=true',
    )
    expect(recordsSearch({ limit: 100 })).toBe('?limit=100')
    expect(recordsSearch()).toBe('')
    expect(whereSearch({ status: 'open' })).toBe('?where.status=open')
    expect(whereSearch()).toBe('')
  })
})

describe('a record’s values', () => {
  it('shows a choice as itself, a boolean as Yes or No, and nothing as a dash', () => {
    expect(shownValue(fieldNamed('severity'), 'high')).toBe('high')
    expect(shownValue(fieldNamed('urgent'), true)).toBe('Yes')
    expect(shownValue(fieldNamed('urgent'), false)).toBe('No')
    expect(shownValue(fieldNamed('opened_on'), null)).toBe('—')
    expect(shownValue(fieldNamed('cost'), 0)).toBe('0')
  })

  it('turns a local date and time into ISO 8601 with the browser’s offset, and back', () => {
    const sent = fromDatetimeLocal('2026-12-03T10:30') as string
    expect(sent).toMatch(/^2026-12-03T10:30:00[+-]\d{2}:\d{2}$/)
    expect(new Date(sent).getTime()).toBe(new Date('2026-12-03T10:30').getTime())
    expect(toDatetimeLocal(sent)).toBe('2026-12-03T10:30')
    expect(fromDatetimeLocal('')).toBeNull()
  })

  it('sends every input that holds a value for a new record, and only what changed for an old one', () => {
    const fields = INCIDENT_FIELDS
    const empty = initialFormValues(fields, null)
    expect(empty).toEqual({ summary: '', severity: 'low', status: 'open', opened_on: '', reporter: '', urgent: false, cost: '' })
    expect(createData(fields, { ...empty, summary: 'Disk full', cost: '12.5' })).toEqual({
      summary: 'Disk full', severity: 'low', status: 'open', urgent: false, cost: 12.5,
    })
    const start = initialFormValues(fields, INCIDENT_ONE)
    expect(changedData(fields, start, { ...start, summary: 'Disk almost full', opened_on: '' })).toEqual({
      summary: 'Disk almost full', opened_on: null,
    })
    expect(changedData(fields, start, start)).toEqual({})
    expect(fieldValueOf(fieldNamed('cost'), 'lots')).toBe('lots')
  })

  it('detects when a record already matches every field in an action’s set map', () => {
    const close: RecordActionView = { name: 'close', label: 'Close', type: 'incident', set: { status: 'closed' }, confirm: null, can_run: true }
    expect(isActionAlreadyApplied(close, INCIDENT_ONE)).toBe(false)
    expect(isActionAlreadyApplied(close, { ...INCIDENT_ONE, data: { ...INCIDENT_ONE.data, status: 'closed' } })).toBe(true)
    expect(isActionAlreadyApplied(close, { ...INCIDENT_ONE, data: { ...INCIDENT_ONE.data, status: 'closed' }, withheld: ['status'] })).toBe(false)
    expect(isActionAlreadyApplied({ ...close, set: undefined }, INCIDENT_ONE)).toBe(false)
    const clear: RecordActionView = { ...close, set: { opened_on: null } }
    expect(isActionAlreadyApplied(clear, INCIDENT_ONE)).toBe(false)
    expect(isActionAlreadyApplied(clear, { ...INCIDENT_ONE, data: { summary: 'Disk full' } })).toBe(true)
  })
})
