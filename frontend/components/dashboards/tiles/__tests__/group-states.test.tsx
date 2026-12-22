/**
 * PRD-300 US-230, US-231 — tile states 1 to 9 on a `List` (as a `Table` has them: rows kept under the line where a
 * state keeps figures) and a `Progress` (as a `Stat` has them: the line alone, the figure a dash), for a manager and
 * for anyone else, in the frame's own words.
 */
import { cleanup, fireEvent, screen, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { relativeTime } from '@/lib/dashboards/format'
import {
  BACKGROUND_PAUSED,
  NOTHING_TO_SHOW,
  NOT_AVAILABLE_HERE,
  NOT_YOURS,
  NO_FIGURE,
  WAITING_FIRST_FIGURES,
  askToConnect,
  lastRefreshed,
  partialLine,
} from '@/lib/dashboards/labels'

import { groupStatesSample } from '../components-page/sample-groups'
import { AGO, before } from '../components-page/sample-parts'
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

const ORDER = ['working', 'pending', 'nothing', 'partial', 'stale', 'failed', 'connect', 'paused', 'hidden'] as const
type StateKey = (typeof ORDER)[number]

const LIST = 'Orders not yet sent'
const PROGRESS = 'Orders this month'

async function drawStates(tile: TileContextValue) {
  drawn(groupStatesSample(NOW, 'sample_group_states_test'), tile)
  const lists = await screen.findAllByRole('region', { name: LIST })
  const progresses = screen.getAllByRole('region', { name: PROGRESS })
  const at = (tiles: readonly HTMLElement[]) => (key: StateKey) => tiles[ORDER.indexOf(key)]
  return { list: at(lists), progress: at(progresses) }
}

function lineOf(tile: HTMLElement): HTMLElement {
  return within(tile).getByRole('status')
}

function rowCount(tile: HTMLElement): number {
  return within(tile).queryAllByRole('listitem').length
}

describe('states 1 to 9 on a List and a Progress, for a manager', () => {
  it('draws working tiles with their rows and their bar, and no state line', async () => {
    const { list, progress } = await drawStates(MANAGER)
    expect(rowCount(list('working'))).toBe(2)
    expect(within(list('working')).getByText('Showing 2 of 2')).toBeInTheDocument()
    expect(within(progress('working')).getByRole('progressbar')).toHaveAttribute('aria-valuenow', '82')
    expect(within(list('working')).queryByRole('status')).toBeNull()
    expect(within(progress('working')).queryByRole('status')).toBeNull()
  })

  it('says waiting and nothing to show in words, with no rows and a dash for the figure', async () => {
    const { list, progress } = await drawStates(MANAGER)
    expect(lineOf(list('pending'))).toHaveTextContent(WAITING_FIRST_FIGURES)
    expect(within(progress('pending')).getByText(NO_FIGURE)).toBeInTheDocument()
    expect(lineOf(list('nothing'))).toHaveTextContent(NOTHING_TO_SHOW)
    expect(rowCount(list('nothing'))).toBe(0)
    expect(within(progress('nothing')).queryByRole('progressbar')).toBeNull()
  })

  it('keeps the rows under a partial, an out-of-date and a failed line, and the figure only where it is kept', async () => {
    const { list, progress } = await drawStates(MANAGER)
    expect(lineOf(list('partial'))).toHaveTextContent(partialLine('Shop'))
    expect(rowCount(list('partial'))).toBe(2)
    expect(lineOf(list('stale'))).toHaveTextContent(lastRefreshed(relativeTime(before(NOW, AGO.days(3)), NOW)))
    expect(rowCount(list('stale'))).toBe(2)
    expect(lineOf(list('failed'))).toHaveTextContent('Payments refused the request.')
    expect(rowCount(list('failed'))).toBe(2)
    expect(within(progress('failed')).getByText(NO_FIGURE)).toBeInTheDocument()
    expect(within(progress('failed')).queryByRole('progressbar')).toBeNull()
  })

  it('offers the action each state names: Refresh, Open Tools, Connect', async () => {
    const onRefresh = vi.fn()
    const { list, progress } = await drawStates({ ...MANAGER, onRefresh })
    fireEvent.click(within(list('stale')).getByRole('button', { name: 'Refresh' }))
    expect(onRefresh).toHaveBeenCalledTimes(1)
    expect(within(progress('failed')).getByRole('link', { name: 'Open Tools' })).toHaveAttribute('href', '/tools')
    expect(within(list('connect')).getByRole('link', { name: 'Connect Helpdesk' })).toHaveAttribute('href', '/tools?app=helpdesk')
  })

  it('says why figures are not refreshing here, and that a figure is not theirs to see, with no action', async () => {
    const { list, progress } = await drawStates(MANAGER)
    expect(lineOf(progress('paused'))).toHaveTextContent(NOT_AVAILABLE_HERE)
    expect(lineOf(list('paused'))).toHaveTextContent(BACKGROUND_PAUSED)
    expect(lineOf(list('hidden'))).toHaveTextContent(NOT_YOURS)
    expect(lineOf(progress('hidden'))).toHaveTextContent(NOT_YOURS)
    for (const tile of [list('hidden'), progress('hidden')]) {
      expect(within(tile).queryByRole('button', { name: 'Refresh' })).toBeNull()
      expect(within(tile).queryByRole('link')).toBeNull()
      expect(rowCount(tile)).toBe(0)
    }
  })
})

describe('states 1 to 9 on a List and a Progress, for anyone else', () => {
  it('reads the words only, and is asked to have the app connected', async () => {
    const { list, progress } = await drawStates({ ...MEMBER, onRefresh: vi.fn() })
    for (const key of ORDER) {
      expect(within(list(key)).queryByRole('link')).toBeNull()
      expect(within(progress(key)).queryByRole('link')).toBeNull()
      expect(within(list(key)).queryByRole('button', { name: 'Refresh' })).toBeNull()
    }
    expect(lineOf(progress('connect'))).toHaveTextContent(`${askToConnect('Helpdesk')}.`)
  })
})
