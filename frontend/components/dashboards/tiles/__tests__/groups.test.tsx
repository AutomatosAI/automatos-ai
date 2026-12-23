/**
 * PRD-300 US-230 to US-232 — the three components Wave 2b adds, drawn from stored messages by the A2UI renderer on
 * the dashboard catalogue: a `List` (a row's four parts, a title alone, a time as a moment, a day or plain text, its
 * limit and footer, no items, and a status in the tone its word has in the list's `tones` (D22), from a source and
 * written out, the word in full and in any case, and the neutral chip for any other status), a `Progress` (the figure, "of" the target and unit, the bar's role and values, a share
 * over 100, a target of zero, no figure, no target, and the line that says a manager set the target on the tile) and
 * a `Section` (its title names the group, its children drawn in order, a row inside it). Nothing is mocked; each
 * assertion is on what a person or a screen reader gets.
 */
import { cleanup, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { dayWords, timeAt } from '@/lib/dashboards/format'
import {
  FIGURE_NOT_A_NUMBER,
  NOTHING_TO_SHOW,
  NO_FIGURE_YET,
  NO_TARGET,
  TARGET_NOT_ABOVE_ZERO,
  TARGET_ON_TILE,
  ofTarget,
  perCent,
  shareLine,
} from '@/lib/dashboards/labels'
import type { FeedState, PageComponent } from '@/lib/dashboards/types'

import { listSample, progressSample, sectionSample } from '../components-page/sample-groups'
import { AGO, SHOP, before, bound, feedState, heading, paragraph, sampleMessage } from '../components-page/sample-parts'
import { TONE_INK } from '../list-view'
import { NOW, drawn, fixClock } from './tile-fixtures'

fixClock()

afterEach(cleanup)

async function tile(name: string) {
  return screen.findByRole('region', { name })
}

/** A message of one part under the root, with no feed. */
function only(part: PageComponent) {
  return sampleMessage(`sample_${part.id}`, [part.id], [part], {})
}

function rowsOf(list: HTMLElement): HTMLElement[] {
  return within(list).getAllByRole('listitem')
}

describe('List', () => {
  it('draws each row with its title, its second line, its status in words and its time', async () => {
    drawn(listSample(NOW))
    const [first] = rowsOf(await tile('Orders not yet sent'))
    expect(within(first).getByText('Order 1041 · North shop')).toBeInTheDocument()
    expect(within(first).getByText('12 kg · 3 items')).toHaveClass('text-muted-foreground')
    expect(within(first).getByText('Overdue')).toBeInTheDocument()
    expect(within(first).getByText(timeAt(before(NOW, AGO.days(2)), NOW))).toHaveClass('font-mono')
  })

  it('draws a status in the tone its word has, the word written in full, and any other status in the neutral chip', async () => {
    drawn(listSample(NOW))
    const waiting = await tile('Orders not yet sent')
    expect(within(waiting).getByText('Overdue')).toHaveClass(TONE_INK.bad)
    expect(within(waiting).getByText('Waiting')).toHaveClass(TONE_INK.warn)
    expect(within(waiting).getByText('Paid')).toHaveClass(TONE_INK.good)
    const neutral = within(waiting).getByText('Not sent')
    expect(neutral).toHaveClass('text-foreground')
    expect(neutral.className).not.toMatch(/success|destructive|warn-ink/)
    for (const chip of [within(waiting).getByText('Overdue'), within(waiting).getByText('Paid')]) {
      expect(chip).toHaveClass('rounded-full', 'border', 'border-border')
    }
  })

  it('writes a date as a day, a date and time as a moment, and any other time as its text', async () => {
    drawn(listSample(NOW))
    const rows = rowsOf(await tile('Orders not yet sent'))
    const yesterday = before(NOW, AGO.days(1)).slice(0, 10)
    expect(within(rows[1]).getByText(dayWords(yesterday, NOW, { timeZone: 'UTC' }))).toBeInTheDocument()
    expect(within(rows[1]).queryByText(yesterday)).toBeNull()
    expect(within(rows[2]).getByText(timeAt(before(NOW, AGO.hours(3)), NOW))).toBeInTheDocument()
    expect(within(rows[3]).getByText('this morning')).toBeInTheDocument()
  })

  it('shows at most its limit, and says Showing n of total, or Showing n with no total', async () => {
    drawn(listSample(NOW))
    const waiting = await tile('Orders not yet sent')
    expect(rowsOf(waiting)).toHaveLength(4)
    expect(within(waiting).queryByText('Order 1053 · Online')).toBeNull()
    expect(within(waiting).getByText('Showing 4 of 6')).toBeInTheDocument()
    expect(within(await tile('Tasks for today')).getByText('Showing 2')).toBeInTheDocument()
  })

  it('draws a row with a title alone as the title and nothing else', async () => {
    drawn(listSample(NOW))
    const [alone] = rowsOf(await tile('Tasks for today'))
    expect(alone).toHaveTextContent(/^Check the stock count$/)
  })

  it('draws items written into the page, as text and never as markup', async () => {
    const words = '<b>Bold</b> and **not markdown**'
    const { container } = drawn(only({ id: 'notes', component: 'List', label: 'Notes', items: [{ title: words, status: 'Open', time: 3 }] }))
    const notes = await tile('Notes')
    expect(within(notes).getByText(words)).toBeInTheDocument()
    expect(within(notes).getByText('Open')).toBeInTheDocument()
    expect(within(notes).getByText('3')).toBeInTheDocument()
    expect(container.querySelector('b')).toBeNull()
    expect(within(notes).getByText('Showing 1')).toBeInTheDocument()
  })

  it.each([
    ['from a source', 'Sent from a source'],
    ['written out', 'Written out'],
  ])('tones a matching word in another case and with spaces around it, and no other status, for a list %s', async (kind, label) => {
    const tones = [{ status: 'Overdue', tone: 'bad' }, { status: 'paid', tone: 'good' }]
    const items = [
      { title: 'One', status: '  OVERDUE ' },
      { title: 'Two', status: 'PAID' },
      { title: 'Three', status: 'Paid late' },
      { title: 'Four', status: 7 },
    ]
    const fromSource = kind === 'from a source'
    const part: PageComponent = fromSource
      ? { id: 'queue', component: 'List', label, items: bound('queue', 'rows'), tones, feed: 'queue' }
      : { id: 'queue', component: 'List', label, items, tones }
    const states: Record<string, FeedState> = fromSource
      ? { queue: feedState(NOW, { status: 'ok', source: SHOP, data: { rows: items, total: 4 } }) }
      : {}
    drawn(sampleMessage('sample_tones', ['queue'], [part], states))
    const list = await tile(label)
    expect(within(list).getByText('OVERDUE')).toHaveClass(TONE_INK.bad)
    expect(within(list).getByText('PAID')).toHaveClass(TONE_INK.good)
    for (const neutral of [within(list).getByText('Paid late'), within(list).getByText('7')]) {
      expect(neutral).toHaveClass('text-foreground')
      expect(neutral.className).not.toMatch(/success|destructive|warn-ink/)
    }
  })

  it('says there is nothing to show for a list with no items', async () => {
    drawn(only({ id: 'empty', component: 'List', label: 'Nothing here', items: [] }))
    const empty = await tile('Nothing here')
    expect(within(empty).getByText(NOTHING_TO_SHOW)).toBeInTheDocument()
    expect(within(empty).queryByRole('list')).toBeNull()
  })
})

describe('Progress', () => {
  it('draws the figure, of its target, and a bar named in words with its three values', async () => {
    drawn(progressSample(NOW))
    const month = await tile('Orders this month')
    expect(within(month).getByText('164')).toBeInTheDocument()
    expect(within(month).getByText(ofTarget('200', null))).toHaveClass('text-muted-foreground')
    const bar = within(month).getByRole('progressbar', { name: perCent(82) })
    expect(bar).toHaveAttribute('aria-valuemin', '0')
    expect(bar).toHaveAttribute('aria-valuemax', '100')
    expect(bar).toHaveAttribute('aria-valuenow', '82')
    expect(bar.firstElementChild).toHaveClass('bg-primary')
  })

  it('says a target typed on the tile was set by a manager', async () => {
    drawn(progressSample(NOW))
    const month = await tile('Orders this month')
    expect(within(month).getByText(shareLine(82, true))).toBeInTheDocument()
  })

  it('fills the bar past its target and says the real share, with no manager line for a bound target', async () => {
    drawn(progressSample(NOW))
    const hours = await tile('Hours logged this week')
    expect(within(hours).getByText(ofTarget('100', 'hours'))).toBeInTheDocument()
    const bar = within(hours).getByRole('progressbar', { name: perCent(130) })
    expect(bar).toHaveAttribute('aria-valuenow', '100')
    expect(within(hours).getByText('130%')).toBeInTheDocument()
    expect(within(hours).queryByText(new RegExp(TARGET_ON_TILE))).toBeNull()
  })

  it('draws no bar for a target of zero, and says why', async () => {
    drawn(only({ id: 'zero', component: 'Progress', label: 'Visits', value: 12, of: 0 }))
    const zero = await tile('Visits')
    expect(within(zero).getByText('12')).toBeInTheDocument()
    expect(within(zero).getByText(TARGET_NOT_ABOVE_ZERO)).toBeInTheDocument()
    expect(within(zero).queryByRole('progressbar')).toBeNull()
  })

  it('draws no bar when the figure or the target has not arrived, and says which', async () => {
    const target = { '@path': '/feeds/goal/data/value' }
    const parts: PageComponent[] = [
      { id: 'no_value', component: 'Progress', label: 'No figure', value: { '@path': '/feeds/none/data/value' }, of: 10 },
      { id: 'no_target', component: 'Progress', label: 'No target', value: 4, of: target },
    ]
    drawn(sampleMessage('sample_missing', ['no_value', 'no_target'], parts, {}))
    const noValue = await tile('No figure')
    expect(within(noValue).getByText(NO_FIGURE_YET)).toBeInTheDocument()
    expect(within(noValue).queryByRole('progressbar')).toBeNull()
    const noTarget = await tile('No target')
    expect(within(noTarget).getByText('4')).toBeInTheDocument()
    expect(within(noTarget).getByText(NO_TARGET)).toBeInTheDocument()
    expect(within(noTarget).queryByRole('progressbar')).toBeNull()
  })

  it('reads a figure a source sends as text, and says so when the text is not a number', async () => {
    const parts: PageComponent[] = [
      { id: 'as_text', component: 'Progress', label: 'Paid so far', value: { '@path': '/feeds/paid/data/value' }, of: 2500, feed: 'paid' },
      { id: 'not_number', component: 'Progress', label: 'Paid by now', value: { '@path': '/feeds/word/data/value' }, of: 2500, feed: 'word' },
    ]
    drawn(sampleMessage('sample_text', ['as_text', 'not_number'], parts, {
      paid: feedState(NOW, { status: 'ok', source: SHOP, data: { value: '1250.00' } }),
      word: feedState(NOW, { status: 'ok', source: SHOP, data: { value: 'about half' } }),
    }))
    const asText = await tile('Paid so far')
    expect(within(asText).getByRole('progressbar', { name: perCent(50) })).toHaveAttribute('aria-valuenow', '50')
    expect(within(asText).queryByText(NO_FIGURE_YET)).toBeNull()
    const notNumber = await tile('Paid by now')
    expect(within(notNumber).getByText(FIGURE_NOT_A_NUMBER)).toBeInTheDocument()
    expect(within(notNumber).queryByRole('progressbar')).toBeNull()
  })
})

describe('Section', () => {
  it('is a group named by its title, drawn as a heading', async () => {
    drawn(sectionSample(NOW))
    const orders = await screen.findByRole('region', { name: 'Orders' })
    expect(orders.tagName).toBe('SECTION')
    expect(within(orders).getByRole('heading', { level: 2, name: 'Orders' })).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'Money' })).toBeInTheDocument()
  })

  it('holds a row of tiles, and only its own children', async () => {
    drawn(sectionSample(NOW))
    const orders = await screen.findByRole('region', { name: 'Orders' })
    expect(within(orders).getByRole('region', { name: 'Orders this week' })).toBeInTheDocument()
    expect(within(orders).getByRole('region', { name: 'Returns this week' })).toBeInTheDocument()
    expect(within(orders).queryByRole('region', { name: 'Sales this week' })).toBeNull()
    expect(within(screen.getByRole('region', { name: 'Money' })).getByRole('region', { name: 'Sales this week' })).toBeInTheDocument()
  })

  it('draws its children in their order', async () => {
    const parts: PageComponent[] = [
      { id: 'week', component: 'Section', title: 'This week', children: ['intro', 'sub'] },
      paragraph('intro', 'First the words.'),
      heading('sub', 'Then a heading'),
    ]
    drawn(sampleMessage('sample_order', ['week'], parts, {}))
    const week = await screen.findByRole('region', { name: 'This week' })
    const words = within(week).getByText('First the words.')
    const sub = within(week).getByRole('heading', { name: 'Then a heading' })
    expect(words.compareDocumentPosition(sub) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })
})
