/**
 * PRD-300 US-210 — every tile state, on a `Stat` and a `Chart`, for a manager and for anyone else, in both forms
 * (figures kept under the line, and the line alone). States 1 to 9 come from the feed; 10 to 12 from the page. Each
 * state has its words and its icon, never colour alone; a manager gets the one action the state names, anyone else
 * the words only.
 */
import { cleanup, fireEvent, screen, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { relativeTime } from '@/lib/dashboards/format'
import {
  BACKGROUND_PAUSED,
  CHANGED_NOT_SAVED,
  NOTHING_TO_SHOW,
  NOT_AVAILABLE_HERE,
  NOT_YOURS,
  NO_FIGURE,
  REFRESHING,
  SELECTED,
  WAITING_FIRST_FIGURES,
  askToConnect,
  lastRefreshed,
  partialLine,
  tileMenu,
} from '@/lib/dashboards/labels'
import {
  ADDED_NOT_SAVED,
  ATTACHED_TO_AUTO,
  MARK_CHANGED,
  MARK_CHANGING,
  MARK_LEAVING,
  MARK_NEW,
} from '@/lib/dashboards/labels-tell-auto'

import { AGO, before } from '../components-page/sample-parts'
import { feedStatesSample, pageStateSample } from '../components-page/sample-states'
import type { TileContextValue } from '../tile-context'
import { MANAGER, MEMBER, NOW, drawn, fixClock } from './tile-fixtures'

vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode; className?: string }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}))

fixClock()

afterEach(cleanup)

/** The states' order in the sample: 1 to 9. */
const ORDER = ['working', 'pending', 'nothing', 'partial', 'stale', 'failed', 'connect', 'paused', 'hidden'] as const
type StateKey = (typeof ORDER)[number]

const STAT = 'Orders this week'
const CHART = 'Orders by day'

async function drawStates(tile: TileContextValue) {
  drawn(feedStatesSample(NOW, 'sample_states_test'), tile)
  const stats = await screen.findAllByRole('region', { name: STAT })
  const charts = screen.getAllByRole('region', { name: CHART })
  const at = (tiles: readonly HTMLElement[]) => (key: StateKey) => tiles[ORDER.indexOf(key)]
  return { stat: at(stats), chart: at(charts) }
}

function lineOf(tile: HTMLElement): HTMLElement {
  return within(tile).getByRole('status')
}

/** The names of the buttons a tile has. */
function buttonsIn(tile: HTMLElement): readonly (string | null)[] {
  return within(tile).queryAllByRole('button').map((button) => button.getAttribute('aria-label'))
}

function expectIcon(tile: HTMLElement): void {
  expect(lineOf(tile).querySelector('svg')).not.toBeNull()
}

describe('states 1 to 9, for a manager', () => {
  it('draws a working tile with its figures and no state line', async () => {
    const { stat, chart } = await drawStates(MANAGER)
    expect(within(stat('working')).getByText('186')).toBeInTheDocument()
    expect(within(stat('working')).queryByRole('status')).toBeNull()
    expect(within(chart('working')).getByRole('img', { name: `${CHART}, Day 1 to Day 7: bar chart` })).toBeInTheDocument()
  })

  it('says waiting, nothing to show and part of the answer in words with an icon, and offers no action', async () => {
    const { stat, chart } = await drawStates(MANAGER)
    expect(lineOf(stat('pending'))).toHaveTextContent(WAITING_FIRST_FIGURES)
    expect(within(stat('pending')).getByText(NO_FIGURE)).toBeInTheDocument()
    expect(lineOf(chart('nothing'))).toHaveTextContent(NOTHING_TO_SHOW)
    expect(lineOf(stat('partial'))).toHaveTextContent(partialLine('Shop'))
    expect(within(stat('partial')).getByText('186')).toBeInTheDocument()
    for (const key of ['pending', 'nothing', 'partial'] as const) {
      expectIcon(stat(key))
      expect(within(stat(key)).queryByRole('button')).toBeNull()
      expect(within(stat(key)).queryByRole('link')).toBeNull()
    }
  })

  it('offers Refresh on an out-of-date tile, which asks the page to refresh', async () => {
    const onRefresh = vi.fn()
    const { stat } = await drawStates({ ...MANAGER, onRefresh })
    const stale = stat('stale')
    expect(lineOf(stale)).toHaveTextContent(lastRefreshed(relativeTime(before(NOW, AGO.days(3)), NOW)))
    expect(within(stale).getByText('186')).toBeInTheDocument()
    expectIcon(stale)
    fireEvent.click(within(stale).getByRole('button', { name: 'Refresh' }))
    expect(onRefresh).toHaveBeenCalledTimes(1)
  })

  it('offers Open Tools on a failed tile: the source’s own sentence, with figures kept dated or the line alone', async () => {
    const { stat, chart } = await drawStates(MANAGER)
    for (const tile of [stat('failed'), chart('failed')]) {
      expect(lineOf(tile)).toHaveTextContent('Payments refused the request.')
      expect(within(tile).getByRole('link', { name: 'Open Tools' })).toHaveAttribute('href', '/tools')
      expectIcon(tile)
    }
    expect(within(stat('failed')).getByText(NO_FIGURE)).toBeInTheDocument()
    expect(within(chart('failed')).getByText(lastRefreshed(relativeTime(before(NOW, AGO.days(4)), NOW)))).toBeInTheDocument()
  })

  it('offers Connect on a tile whose app is not connected, going to that app on the Tools page', async () => {
    const { stat, chart } = await drawStates(MANAGER)
    for (const tile of [stat('connect'), chart('connect')]) {
      expect(within(tile).getByRole('link', { name: 'Connect Helpdesk' })).toHaveAttribute('href', '/tools?app=helpdesk')
      expect(within(tile).getByText('Helpdesk · not connected')).toBeInTheDocument()
    }
  })

  it('says why figures are not refreshing here, and that a figure is not theirs to see, with no action', async () => {
    const { stat, chart } = await drawStates(MANAGER)
    expect(lineOf(stat('paused'))).toHaveTextContent(NOT_AVAILABLE_HERE)
    expect(lineOf(chart('paused'))).toHaveTextContent(BACKGROUND_PAUSED)
    expect(lineOf(stat('hidden'))).toHaveTextContent(NOT_YOURS)
    for (const tile of [stat('paused'), chart('paused'), stat('hidden'), chart('hidden')]) {
      expectIcon(tile)
      expect(within(tile).queryByRole('link')).toBeNull()
    }
    // A tile with no figures has no button at all. The paused chart keeps its figures (dated), so it has the tile's
    // menu, for "Show the figures" (14 Dec 2026), and no other button: the state itself offers no action.
    for (const tile of [stat('paused'), stat('hidden'), chart('hidden')]) expect(within(tile).queryByRole('button')).toBeNull()
    expect(buttonsIn(chart('paused'))).toEqual([tileMenu(CHART)])
  })
})

describe('states 1 to 9, for anyone else', () => {
  it('reads the words only: no Refresh, no Open Tools, no Connect', async () => {
    const { stat, chart } = await drawStates({ ...MEMBER, onRefresh: vi.fn() })
    for (const key of ORDER) {
      expect(within(stat(key)).queryByRole('button')).toBeNull()
      expect(within(stat(key)).queryByRole('link')).toBeNull()
      expect(within(chart(key)).queryByRole('link')).toBeNull()
    }
    expect(lineOf(stat('stale'))).toHaveTextContent(lastRefreshed(relativeTime(before(NOW, AGO.days(3)), NOW)))
    expect(lineOf(chart('failed'))).toHaveTextContent('Payments refused the request.')
  })

  it('is asked to have an owner or admin connect the app', async () => {
    const { stat } = await drawStates(MEMBER)
    expect(lineOf(stat('connect'))).toHaveTextContent(`${askToConnect('Helpdesk')}.`)
    expectIcon(stat('connect'))
  })
})

describe('states 10 to 12, from the page', () => {
  it('marks a tile whose source is an app as refreshing, keeping its figures', async () => {
    drawn(pageStateSample(NOW, 'refresh', 'Refreshing'), { ...MANAGER, refreshing: true })
    const tile = await screen.findByRole('region', { name: STAT })
    expect(within(tile).getByText(REFRESHING)).toBeInTheDocument()
    expect(within(tile).getByText('186')).toBeInTheDocument()
  })

  it('draws no refreshing mark when the page is not refreshing', async () => {
    drawn(pageStateSample(NOW, 'still', 'Still'), MANAGER)
    const tile = await screen.findByRole('region', { name: STAT })
    expect(within(tile).queryByText(REFRESHING)).toBeNull()
  })

  it('says in words which tile is changed and not saved, and which is selected', async () => {
    const tile = { ...MANAGER, changedIds: new Set(['marked_stat']), selectedId: 'marked_chart' }
    drawn(pageStateSample(NOW, 'marked', 'Marked'), tile)
    const changed = await screen.findByRole('region', { name: STAT })
    const selected = screen.getByRole('region', { name: CHART })
    expect(within(changed).getByText(CHANGED_NOT_SAVED)).toBeInTheDocument()
    expect(within(changed).queryByText(SELECTED)).toBeNull()
    expect(within(selected).getByText(SELECTED)).toBeInTheDocument()
    expect(within(selected).queryByText(CHANGED_NOT_SAVED)).toBeNull()
  })
})

describe('the "Tell Auto" bar’s marks, in words', () => {
  it('says which tile is attached, and which one Auto is changing, with its sheen', async () => {
    const tile = { ...MANAGER, attachedIds: new Set(['bar_stat']), marks: new Map([['bar_chart', 'changing' as const]]) }
    drawn(pageStateSample(NOW, 'bar', 'Bar'), tile)
    const stat = await screen.findByRole('region', { name: STAT })
    const chart = screen.getByRole('region', { name: CHART })
    expect(within(stat).getByText(ATTACHED_TO_AUTO)).toBeInTheDocument()
    expect(within(stat).queryByTestId('sheen')).toBeNull()
    expect(within(chart).getByText(MARK_CHANGING)).toBeInTheDocument()
    expect(within(chart).getByTestId('sheen')).toHaveAttribute('aria-hidden')
  })

  it('says what Auto’s answer did to each tile, and what is kept and not saved', async () => {
    const marks = [['changed', MARK_CHANGED], ['new', MARK_NEW], ['leaving', MARK_LEAVING], ['kept', CHANGED_NOT_SAVED], ['kept_new', ADDED_NOT_SAVED]] as const
    for (const [mark, words] of marks) {
      drawn(pageStateSample(NOW, mark, 'Marks'), { ...MANAGER, marks: new Map([[`${mark}_stat`, mark]]) })
      const stat = await screen.findByRole('region', { name: STAT })
      expect(within(stat).getByText(words)).toBeInTheDocument()
      expect(stat).toHaveAttribute('data-tile-mark', mark)
      cleanup()
    }
  })

  it('attaches a tile by a click, or by Enter on it, while "Attach a tile" waits', async () => {
    const onPickTile = vi.fn()
    drawn(pageStateSample(NOW, 'pick', 'Pick'), { ...MANAGER, onPickTile })
    const stat = await screen.findByRole('region', { name: STAT })
    fireEvent.click(stat)
    fireEvent.keyDown(screen.getByRole('region', { name: CHART }), { key: 'Enter' })
    expect(onPickTile.mock.calls).toEqual([['pick_stat'], ['pick_chart']])
  })
})
