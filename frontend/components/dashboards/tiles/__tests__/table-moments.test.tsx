/**
 * PRD-315 2.10 — a table's column of ISO timestamps reads as "21 Dec, 09:00", and so do a figure that is one, a
 * chart's readout and the table of a chart's figures. A column is one only when every value in it is a timestamp:
 * any other text is never rewritten.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { dateValue } from '@/lib/dashboards/format'

vi.mock('recharts', async () => (await import('./recharts-stub')).RECHARTS_STUB)

import { ChartScreenTable } from '../chart-table'
import { ChartTip } from '../chart-tip'
import { StatView } from '../stat-view'
import { momentKeys } from '../table-data'
import { TableView } from '../table-view'

const MADE = '2026-12-21T09:00:19.987835+00:00'
const LATER = '2026-12-21T10:30:00Z'
const COLUMNS = [{ key: 'title', label: 'Title' }, { key: 'made', label: 'Made' }]

function cells(): string[] {
  return screen.getAllByRole('cell').map((cell) => cell.textContent ?? '')
}

afterEach(cleanup)

describe('a table column of timestamps', () => {
  it('is written in words, a missing one left empty', () => {
    render(<TableView columns={COLUMNS} rows={[{ title: 'Report', made: MADE }, { title: 'Note', made: null }]} data={null} showsFigures />)
    expect(cells()).toEqual(['Report', dateValue(MADE, true), 'Note', ''])
    expect(dateValue(MADE, true)).not.toContain('T09')
    expect(dateValue(MADE, true, { locale: 'en-GB', timeZone: 'UTC', now: new Date(MADE) })).toBe('21 Dec, 09:00')
  })

  it('keeps its text to the left, as it was: only a column with a format is one of figures', () => {
    render(<TableView columns={COLUMNS} rows={[{ title: 'Report', made: MADE }]} data={null} showsFigures />)
    expect(screen.getByRole('columnheader', { name: 'Made' })).toHaveClass('text-left')
  })

  it('is left as written when one value is any other text', () => {
    render(<TableView columns={COLUMNS} rows={[{ title: MADE, made: MADE }, { title: 'About 2026', made: 'last week' }]} data={null} showsFigures />)
    expect(cells()).toEqual([MADE, MADE, 'About 2026', 'last week'])
  })

  it('is not guessed from days, numbers or an empty column', () => {
    const rows = [{ day: '2026-12-21', count: 20261221, none: '' }]
    const columns = ['day', 'count', 'none'].map((key) => ({ key, label: key }))
    expect([...momentKeys(columns, rows)]).toEqual([])
  })

  it('keeps the exact times of a log', () => {
    render(<TableView columns={COLUMNS} rows={[{ title: 'Started', made: MADE }]} data={null} presentation="log" showsFigures />)
    expect(cells()).toEqual(['Started', MADE])
  })
})

describe('the other places a dashboard writes a timestamp', () => {
  it('are a figure', () => {
    render(<StatView value={MADE} showsFigures />)
    expect(screen.getByText(dateValue(MADE, true))).toBeInTheDocument()
  })

  it("are a chart's readout", () => {
    render(<ChartTip active label={MADE} payload={[{ name: 'Runs', value: 4 }]} />)
    expect(screen.getByText(dateValue(MADE, true))).toBeInTheDocument()
  })

  it("are the table of a chart's figures", () => {
    const figures = { columns: [{ key: 'x', label: 'Point' }], rows: [{ x: MADE }, { x: LATER }] }
    render(<ChartScreenTable label="Runs" figures={figures} />)
    expect(cells()).toEqual([dateValue(MADE, true), dateValue(LATER, true)])
  })
})
