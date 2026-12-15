/**
 * PRD-300 US-208, US-210 — the seven components drawn from stored messages with a data model, by the A2UI renderer
 * on the dashboard catalogue. Nothing is mocked: the library's processor checks every message. Each assertion is on
 * what a person or a screen reader gets.
 */
import { cleanup, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { formatValue } from '@/lib/dashboards/format'
import { NO_FIGURE, NO_VALUE } from '@/lib/dashboards/labels'
import { otherParts, partAlt } from '@/lib/dashboards/labels-chart-view'
import { readMessage } from '@/lib/dashboards/__tests__/fixtures'

import { chartSample, columnsSample, statSample, tableSample } from '../components-page/sample-components'
import { SHOP, feedState, heading, paragraph, sampleMessage, stat } from '../components-page/sample-parts'
import { NOW, drawn, fixClock } from './tile-fixtures'

fixClock()

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

async function tile(name: string) {
  return screen.findByRole('region', { name })
}

describe('the worked example', () => {
  it('draws each part from its stored message and data model', async () => {
    drawn(readMessage(42))

    const orders = await tile('Orders since Monday')
    expect(within(orders).getByText('42')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Orders and tasks this week' })).toBeInTheDocument()
    expect(screen.getByText(/Orders come from the shop's connected app every hour/)).toBeInTheDocument()
    expect(screen.getByRole('img', { name: 'Tasks by status, done to open: bar chart' })).toBeInTheDocument()
    const latest = await tile('Latest orders')
    expect(within(latest).getByRole('columnheader', { name: 'Total' })).toBeInTheDocument()
    expect(within(latest).getByText('1001')).toBeInTheDocument()
    expect(within(latest).getByText(formatValue(42.5, { style: 'currency', currency: 'EUR', digits: 2 }))).toBeInTheDocument()
    expect(within(latest).getByText('Showing 2 of 42')).toBeInTheDocument()
    expect(within(await tile('Tasks by status')).getByText('Automatos · Board · live')).toBeInTheDocument()
  })
})

describe('Stat', () => {
  it('says up and better when more is good and it went up', async () => {
    drawn(statSample(NOW))
    const sales = await tile('Orders this week')
    expect(within(sales).getByText('186')).toBeInTheDocument()
    expect(within(sales).getByText('up')).toBeInTheDocument()
    expect(within(sales).getByText('14')).toBeInTheDocument()
    expect(within(sales).getByText(', better')).toHaveClass('sr-only')
    expect(within(sales).getByText('up').parentElement).toHaveClass('text-success')
    expect(within(sales).getByText('on last week')).toBeInTheDocument()
  })

  it('says up and worse when fewer is good and it went up', async () => {
    drawn(statSample(NOW))
    const returns = await tile('Returns this week')
    expect(within(returns).getByText(', worse')).toBeInTheDocument()
    expect(within(returns).getByText('up').parentElement).toHaveClass('text-destructive')
  })

  it('draws no change line when none is given, and the text colour with no good direction', async () => {
    drawn(statSample(NOW))
    const waiting = await tile('Tasks waiting')
    expect(within(waiting).getByText('3')).toBeInTheDocument()
    expect(within(waiting).queryByText('up')).toBeNull()
    expect(within(waiting).queryByText('down')).toBeNull()
    const made = await tile('Deliverables made')
    expect(within(made).getByText('down').parentElement).toHaveClass('text-foreground')
    expect(within(made).queryByText(/better|worse/)).toBeNull()
  })

  it('draws a dash that a screen reader hears as No figure when there is no value', async () => {
    const empty = sampleMessage('sample_empty', ['nothing'], [stat('nothing', 'Orders today', 'nothing')], {
      nothing: feedState(NOW, { status: 'ok', source: SHOP, data: { change: 2 } }),
    })
    drawn(empty)
    const nothing = await tile('Orders today')
    expect(within(nothing).getByText(NO_VALUE)).toBeInTheDocument()
    expect(within(nothing).getByText(NO_FIGURE)).toHaveClass('sr-only')
  })
})

describe('Chart', () => {
  it('names the tile, its span and its kind for each kind', async () => {
    drawn(chartSample(NOW))
    expect(await screen.findByRole('img', { name: 'Orders by day, Day 1 to Day 7: bar chart' })).toBeInTheDocument()
    expect(screen.getByRole('img', { name: 'Sales, this week against last, Day 1 to Day 7: line chart' })).toBeInTheDocument()
    expect(screen.getByRole('img', { name: 'Sales by day, this week, Day 1 to Day 7: area chart' })).toBeInTheDocument()
    expect(screen.getByRole('img', { name: /^Sales this week, by product: parts of a whole: Coffee/ })).toBeInTheDocument()
  })

  it('names each series of a chart with two in its legend', async () => {
    drawn(chartSample(NOW))
    const lines = await tile('Sales, this week against last')
    const legend = within(lines).getByRole('list')
    expect(within(legend).getByText('This week')).toBeInTheDocument()
    expect(within(legend).getByText('Last week')).toBeInTheDocument()
  })

  it('draws four parts of seven and folds the rest into Other, each share of the true whole (14 Dec)', async () => {
    drawn(chartSample(NOW))
    const parts = await tile('Sales this week, by product')
    const alt = within(parts).getByRole('img').getAttribute('aria-label') ?? ''
    expect(alt.match(/\d+%/g)).toHaveLength(5)
    expect(alt).not.toMatch(/Mugs|Spoons|Filters/)
    expect(alt).toContain(partAlt(otherParts(3), '16%'))
    expect(alt).toContain(partAlt('Coffee', '40%'))
    expect(within(parts).queryByText(/^Showing/)).toBeNull()
  })
})

describe('Table', () => {
  it('says Showing n of total with a total, and Showing n without one', async () => {
    drawn(tableSample(NOW))
    expect(within(await tile('Best sellers this week')).getByText('Showing 5 of 23')).toBeInTheDocument()
    const latest = await tile('Latest orders')
    expect(within(latest).getByText('Showing 3')).toBeInTheDocument()
    expect(within(latest).getAllByRole('row')).toHaveLength(4)
  })

  it('right-aligns a column of figures and puts no link in any cell', async () => {
    drawn(tableSample(NOW))
    const best = await tile('Best sellers this week')
    expect(within(best).getByText('64')).toHaveClass('text-right')
    expect(within(best).getByText('Coffee')).not.toHaveClass('text-right')
    expect(within(best).queryByRole('link')).toBeNull()
  })
})

describe('Heading and Text', () => {
  it('draw their words as plain text, never as markup or markdown', async () => {
    const words = '<b>Bold</b> and **not markdown**'
    const { container } = drawn(sampleMessage('sample_plain', ['title', 'intro'], [heading('title', words), paragraph('intro', words)], {}))
    expect(await screen.findByRole('heading', { name: words })).toBeInTheDocument()
    expect(screen.getAllByText(words)).toHaveLength(2)
    expect(container.querySelector('b')).toBeNull()
    expect(container.querySelector('strong')).toBeNull()
  })
})

describe('Columns', () => {
  it('fall by the dashboard’s measured width: at 600 px, two stay, three fall to one, four fall to two', async () => {
    class SixHundredWide {
      private readonly report: (entries: readonly { contentRect: { width: number } }[]) => void
      constructor(report: (entries: readonly { contentRect: { width: number } }[]) => void) {
        this.report = report
      }
      observe(): void {
        this.report([{ contentRect: { width: 600 } }])
      }
      unobserve(): void {}
      disconnect(): void {}
    }
    vi.stubGlobal('ResizeObserver', SixHundredWide)
    const { container } = drawn(columnsSample(NOW))
    await screen.findByRole('heading', { name: 'Columns of four' })

    const rows = Array.from(container.querySelectorAll('[data-columns]')).map((row) => row.getAttribute('data-columns'))
    expect(rows).toEqual(['2', '1', '2'])
  })

  it('keep every child side by side before the width is measured', async () => {
    const { container } = drawn(columnsSample(NOW))
    await screen.findByRole('heading', { name: 'Columns of four' })

    const rows = Array.from(container.querySelectorAll('[data-columns]')).map((row) => row.getAttribute('data-columns'))
    expect(rows).toEqual(['2', '3', '4'])
  })
})
