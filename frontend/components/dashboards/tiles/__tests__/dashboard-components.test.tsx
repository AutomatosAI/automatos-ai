/**
 * PRD-300 US-218, US-233 — the components page's body: every component with sample content and its tokens (the
 * three of Wave 2b too), then every tile state (states 1 to 9 on a List and a Progress too), drawn from fixed sample
 * messages through `DashboardSurface` with the page's own data model. It calls no route. "How this is made" opens
 * from a sample tile's menu.
 */
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  COMPONENTS_FOCUS_NOTE,
  COMPONENTS_STATES_TITLE,
  COMPONENTS_TITLE,
  COMPONENT_TOKENS,
  FOR_A_MANAGER,
  FOR_A_MEMBER,
  HOW_THIS_IS_MADE,
  ON_A_LIST_AND_A_PROGRESS,
  PART_WORDS,
  STATE_TITLES,
  perCent,
  tileMenu,
  tonesLine,
} from '@/lib/dashboards/labels'

import { DashboardComponents } from '../components-page/dashboard-components'
import { ORDER_TONES } from '../components-page/sample-groups'
import { TONE_INK } from '../list-view'
import { fixClock } from './tile-fixtures'

// The page draws every component and, since the fifteen chart kinds, about twice the samples: each test renders the
// whole page, and the first render (a cold one) passed the default five seconds on a CI runner.
vi.setConfig({ testTimeout: 30_000 })

vi.mock('next/dynamic', async () => {
  const live = await import('../live-surface')
  return { default: () => live.LiveSurface }
})
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode; className?: string }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}))
vi.mock('@/components/shared/page-header', () => ({
  PageHeader: ({ title, titleAccent }: { title: string; titleAccent: string }) => (
    <header>
      <h1>{`${title} ${titleAccent}`}</h1>
    </header>
  ),
}))

fixClock()

const fetchSpy = vi.fn()

beforeEach(() => {
  vi.stubGlobal('fetch', fetchSpy)
  // jsdom has no layout: the app's dropdown measures its trigger.
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  fetchSpy.mockClear()
})

const COMPONENTS = ['Stack', 'Columns', 'Heading', 'Text', 'Section', 'Stat', 'Chart', 'Table', 'List', 'Progress'] as const
/** States 1 to 9 are drawn for a manager and for anyone else on a Stat and a Chart, then on a List and a Progress. */
const FEED_STATE_SAMPLES = 3

describe('the components page body', () => {
  it('shows each component by name with the tokens it paints from, and calls no route', async () => {
    render(<DashboardComponents />)
    expect(screen.getByRole('heading', { level: 1, name: new RegExp(`^${COMPONENTS_TITLE}`) })).toBeInTheDocument()
    for (const name of COMPONENTS) {
      expect(screen.getByRole('heading', { level: 2, name })).toBeInTheDocument()
      for (const token of COMPONENT_TOKENS[name]) expect(screen.getAllByText(token).length).toBeGreaterThan(0)
    }
    expect(await screen.findByRole('region', { name: 'Best sellers this week' })).toBeInTheDocument()
    expect(await screen.findByRole('img', { name: /^Sales this week, by product: parts of a whole/ })).toBeInTheDocument()
    expect(fetchSpy).not.toHaveBeenCalled()
  })

  it('shows all twelve states, from the feed for a manager and for anyone else, on a List and a Progress, and from the page', async () => {
    render(<DashboardComponents />)
    expect(screen.getByRole('heading', { name: COMPONENTS_STATES_TITLE })).toBeInTheDocument()
    expect(screen.getByText(FOR_A_MANAGER)).toBeInTheDocument()
    expect(screen.getByText(FOR_A_MEMBER)).toBeInTheDocument()
    expect(screen.getByText(COMPONENTS_FOCUS_NOTE)).toBeInTheDocument()
    // Each sample draws once its own surface has mounted: wait for the last of them.
    await waitFor(() => expect(screen.getAllByRole('heading', { name: STATE_TITLES[0] })).toHaveLength(FEED_STATE_SAMPLES))
    await screen.findByRole('heading', { name: STATE_TITLES[11] })

    STATE_TITLES.slice(0, 9).forEach((title) => {
      expect(screen.getAllByRole('heading', { name: title })).toHaveLength(FEED_STATE_SAMPLES)
    })
    expect(screen.getByText(ON_A_LIST_AND_A_PROGRESS)).toBeInTheDocument()
    expect(screen.getAllByRole('region', { name: 'Orders not yet sent' })).toHaveLength(1 + 9)
    STATE_TITLES.slice(9).forEach((title) => {
      expect(screen.getAllByRole('heading', { name: title })).toHaveLength(1)
    })
    expect(screen.getByRole('status', { name: /Being drafted/ })).toBeInTheDocument()
  })

  it('shows a list, a figure against its target and a section with sample content', async () => {
    render(<DashboardComponents />)
    const tasks = await screen.findByRole('region', { name: 'Tasks for today' })
    expect(within(tasks).getAllByRole('listitem')).toHaveLength(2)
    const hours = await screen.findByRole('region', { name: 'Hours logged this week' })
    expect(within(hours).getByRole('progressbar', { name: perCent(130) })).toBeInTheDocument()
    const money = await screen.findByRole('region', { name: 'Money' })
    expect(within(money).getByRole('heading', { level: 2, name: 'Money' })).toBeInTheDocument()
    expect(within(money).getByRole('region', { name: 'Sales this week' })).toBeInTheDocument()
  })

  it('shows the three status colours and the plain chip on the list of orders, and says so in How this is made', async () => {
    render(<DashboardComponents />)
    const [orders] = await screen.findAllByRole('region', { name: 'Orders not yet sent' })
    expect(within(orders).getByText('Overdue')).toHaveClass(TONE_INK.bad)
    expect(within(orders).getByText('Waiting')).toHaveClass(TONE_INK.warn)
    expect(within(orders).getByText('Paid')).toHaveClass(TONE_INK.good)
    expect(within(orders).getByText('Not sent')).toHaveClass('text-foreground')
    fireEvent.keyDown(within(orders).getByRole('button', { name: tileMenu('Orders not yet sent') }), { key: 'Enter' })
    fireEvent.click(within(await screen.findByRole('menu')).getByRole('menuitem', { name: HOW_THIS_IS_MADE }))
    const sheet = await screen.findByRole('dialog', { name: 'Orders not yet sent' })
    expect(within(sheet).getByText(tonesLine(ORDER_TONES))).toBeInTheDocument()
  })

  it.each([
    ['Tasks for today', PART_WORDS.List],
    ['Hours logged this week', PART_WORDS.Progress],
  ])('opens How this is made for %s in its own words', async (label, words) => {
    render(<DashboardComponents />)
    const tile = await screen.findByRole('region', { name: label })
    fireEvent.keyDown(within(tile).getByRole('button', { name: tileMenu(label) }), { key: 'Enter' })
    fireEvent.click(within(await screen.findByRole('menu')).getByRole('menuitem', { name: HOW_THIS_IS_MADE }))
    const sheet = await screen.findByRole('dialog', { name: label })
    expect(within(sheet).getByText(words)).toBeInTheDocument()
  })

  it.each([
    ['Orders not yet sent', PART_WORDS.List],
    ['Sales this week', PART_WORDS.Stat],
  ])('opens How this is made for %s itself, not for a tile of another sample', async (label, words) => {
    render(<DashboardComponents />)
    const [tile] = await screen.findAllByRole('region', { name: label })
    fireEvent.keyDown(within(tile).getByRole('button', { name: tileMenu(label) }), { key: 'Enter' })
    fireEvent.click(within(await screen.findByRole('menu')).getByRole('menuitem', { name: HOW_THIS_IS_MADE }))
    const sheet = await screen.findByRole('dialog', { name: label })
    expect(within(sheet).getByText(words)).toBeInTheDocument()
  })

  it('opens How this is made for a sample tile from its menu', async () => {
    render(<DashboardComponents />)
    const tile = await screen.findByRole('region', { name: 'Best sellers this week' })
    fireEvent.keyDown(within(tile).getByRole('button', { name: tileMenu('Best sellers this week') }), { key: 'Enter' })
    fireEvent.click(within(await screen.findByRole('menu')).getByRole('menuitem', { name: HOW_THIS_IS_MADE }))

    const sheet = await screen.findByRole('dialog', { name: 'Best sellers this week' })
    expect(within(sheet).getByText(PART_WORDS.Table)).toBeInTheDocument()
    expect(within(sheet).getByText('Shop · List orders')).toBeInTheDocument()
  })
})
