/**
 * PRD-300 US-216 — "How this is made", for each of the three kinds of source: a connected app (refreshes on a timer,
 * says its last run), Automatos (read as the page opens, with each person's own access) and a module's records (read
 * by the module's own record rules). Every line comes from the labels; the sheet is drawn from what it is given. A list
 * with status colours says which words are marked and as what, and that the marks are part of the dashboard (D22).
 */
import { cleanup, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { dayWords, formatValue, timeAt } from '@/lib/dashboards/format'
import {
  AUTOMATOS_SOURCE,
  EACH_OWN_ACCESS,
  HOW_MADE_NOTE,
  HOW_THIS_IS_MADE,
  MANAGERS_ONLY_LINE,
  PART_WORDS,
  READ_AS_YOU_OPEN,
  SHEET_ASKS_FOR,
  SHEET_EVERYONE_WHO_CAN_SEE,
  SHEET_REFRESHES,
  SHEET_SOURCE,
  SHEET_TONES,
  UNCHECKED_PROMISE,
  asModuleAllows,
  changedBy,
  lastRefreshedIn,
  madeBy,
  moduleRecords,
  noModelReads,
  readByModuleRules,
  tonesLine,
} from '@/lib/dashboards/labels'
import type { DashboardRecord, FeedSource, FeedState } from '@/lib/dashboards/types'

import { AGO, BOARD, SHOP, before, feedState, sampleRecord } from '../components-page/sample-parts'
import { madeLines, promiseLine, refreshLines, whoLines } from '../how-made-lines'
import { HowMadeSheet } from '../how-made-sheet'
import { NOW, fixClock } from './tile-fixtures'

fixClock()

afterEach(cleanup)

const STOCK: FeedSource = { kind: 'module', module: 'Inventory', name: 'Stock levels' }
const LABEL = 'Orders this week'

function stateOf(source: FeedSource): FeedState {
  return feedState(NOW, { status: 'ok', source, data: { value: 186 } })
}

function openSheet(feed: FeedState | undefined, dashboard: DashboardRecord = sampleRecord(NOW)) {
  render(<HowMadeSheet open onOpenChange={vi.fn()} label={LABEL} kind="Stat" feed={feed} dashboard={dashboard} />)
  return screen.getByRole('dialog', { name: LABEL })
}

function lineAfter(sheet: HTMLElement, term: string): string {
  const dt = within(sheet).getByText(term)
  return dt.nextElementSibling?.textContent ?? ''
}

describe('HowMadeSheet', () => {
  it('says which status words a list marks and as what, and that the marks are part of the dashboard', () => {
    const tones = [{ status: 'Overdue', tone: 'bad' }, { status: 'Sent', tone: 'good' }] as const
    render(<HowMadeSheet open onOpenChange={vi.fn()} label="Orders to send" kind="List" feed={stateOf(SHOP)} dashboard={sampleRecord(NOW)} tones={tones} />)
    const sheet = screen.getByRole('dialog', { name: 'Orders to send' })
    expect(lineAfter(sheet, SHEET_TONES)).toBe(tonesLine(tones))
    expect(tonesLine(tones)).toBe('Overdue is marked bad; Sent is marked good. The marks are part of the dashboard, saved and approved with it.')
  })

  it('has no line of status colours for a tile with none', () => {
    const sheet = openSheet(stateOf(SHOP))
    expect(within(sheet).queryByText(SHEET_TONES)).toBeNull()
  })

  it('reads a connected app: its source, what it asks for, its timer and its last run', () => {
    const sheet = openSheet(stateOf(SHOP))
    expect(within(sheet).getByText(PART_WORDS.Stat)).toBeInTheDocument()
    expect(within(sheet).getByText(HOW_THIS_IS_MADE)).toBeInTheDocument()
    expect(lineAfter(sheet, SHEET_SOURCE)).toBe('Shop · List orders')
    expect(lineAfter(sheet, SHEET_ASKS_FOR)).toBe('Orders created since the start of this week (Monday, 00:00 UTC).')
    const ran = lastRefreshedIn(timeAt(before(NOW, AGO.minutes(2)), NOW), formatValue(0.8, { style: 'number', digits: 1 }))
    expect(lineAfter(sheet, SHEET_REFRESHES)).toContain(ran)
    expect(within(sheet).getByText(noModelReads('Shop'))).toBeInTheDocument()
    expect(within(sheet).getByText(SHEET_EVERYONE_WHO_CAN_SEE)).toBeInTheDocument()
    expect(within(sheet).getByText(HOW_MADE_NOTE)).toBeInTheDocument()
  })

  it('reads Automatos as the page opens, with each person’s own access', () => {
    const sheet = openSheet(stateOf(BOARD))
    expect(lineAfter(sheet, SHEET_SOURCE)).toBe(`${AUTOMATOS_SOURCE} · Board`)
    expect(lineAfter(sheet, SHEET_REFRESHES)).toBe(READ_AS_YOU_OPEN)
    expect(within(sheet).getByText(EACH_OWN_ACCESS)).toBeInTheDocument()
    expect(within(sheet).getByText(noModelReads(AUTOMATOS_SOURCE))).toBeInTheDocument()
  })

  it('reads a module’s records by the module’s own record rules', () => {
    const sheet = openSheet(stateOf(STOCK))
    expect(lineAfter(sheet, SHEET_SOURCE)).toBe('Inventory · Stock levels')
    expect(lineAfter(sheet, SHEET_REFRESHES)).toBe(readByModuleRules('Inventory'))
    expect(within(sheet).getByText(asModuleAllows('Inventory'))).toBeInTheDocument()
    expect(within(sheet).getByText(noModelReads(moduleRecords('Inventory')))).toBeInTheDocument()
  })

  it('says who made the dashboard and who changed it last, and who can open a managers-only one', () => {
    const record = { ...sampleRecord(NOW), audience: 'managers' as const }
    const sheet = openSheet(stateOf(SHOP), record)
    expect(within(sheet).getByText(MANAGERS_ONLY_LINE)).toBeInTheDocument()
    expect(within(sheet).getByText(madeBy('Auto', dayWords(record.created_at, NOW), record.described_as))).toBeInTheDocument()
    expect(within(sheet).getByText(changedBy('A manager', dayWords(record.updated_at, NOW)))).toBeInTheDocument()
  })

  it('draws no source lines and no promise for a tile with no feed', () => {
    const sheet = openSheet(undefined)
    expect(within(sheet).queryByText(SHEET_SOURCE)).toBeNull()
    expect(within(sheet).queryByText(/No AI model reads it/)).toBeNull()
    expect(within(sheet).getByText(SHEET_EVERYONE_WHO_CAN_SEE)).toBeInTheDocument()
  })
})

describe('how-made lines', () => {
  it('gives a connected app with no run yet its timer alone', () => {
    const waiting = feedState(NOW, { status: 'pending', source: SHOP, data: null, fetched: null })
    expect(refreshLines(waiting, NOW)).toEqual(['Hourly.'])
  })

  it('names a person who made the dashboard, and no change line when nobody changed it', () => {
    const record: DashboardRecord = {
      ...sampleRecord(NOW),
      made_by_auto: false,
      created_by_name: 'A manager',
      described_as: null,
      updated_at: sampleRecord(NOW).created_at,
    }
    expect(madeLines(record, NOW)).toEqual([madeBy('A manager', dayWords(record.created_at, NOW), null)])
  })

  it('says each kind of source’s audience and promise', () => {
    expect(whoLines(sampleRecord(NOW), stateOf(SHOP))).toEqual([SHEET_EVERYONE_WHO_CAN_SEE])
    expect(whoLines(sampleRecord(NOW), stateOf(BOARD))).toEqual([SHEET_EVERYONE_WHO_CAN_SEE, EACH_OWN_ACCESS])
    expect(promiseLine(stateOf(STOCK))).toBe(noModelReads(moduleRecords('Inventory')))
  })

  it('gives a source that no longer passes its check no timer and no promise of a figure', () => {
    const refused: FeedState = { ...stateOf(SHOP), status: 'failed', source: { kind: 'unchecked' }, every: null, data: null }
    expect(refreshLines(refused, NOW)).toEqual([])
    expect(whoLines(sampleRecord(NOW), refused)).toEqual([SHEET_EVERYONE_WHO_CAN_SEE])
    expect(promiseLine(refused)).toBe(UNCHECKED_PROMISE)
  })
})
