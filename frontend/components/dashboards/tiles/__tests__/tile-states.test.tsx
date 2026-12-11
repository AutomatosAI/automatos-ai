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
} from '@/lib/dashboards/labels'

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
      expect(within(tile).queryByRole('button')).toBeNull()
      expect(within(tile).queryByRole('link')).toBeNull()
    }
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
