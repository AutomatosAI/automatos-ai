/**
 * PRD-300 US-218 — the components page's body: every component with sample content and its tokens, then every tile
 * state, drawn from fixed sample messages through `DashboardSurface` with the page's own data model. It calls no
 * route. "How this is made" opens from a sample tile's menu.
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
  PART_WORDS,
  STATE_TITLES,
  tileMenu,
} from '@/lib/dashboards/labels'

import { DashboardComponents } from '../components-page/dashboard-components'
import { fixClock } from './tile-fixtures'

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

const COMPONENTS = ['Stack', 'Columns', 'Heading', 'Text', 'Stat', 'Chart', 'Table'] as const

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

  it('shows all twelve states, from the feed for a manager and for anyone else, and from the page', async () => {
    render(<DashboardComponents />)
    expect(screen.getByRole('heading', { name: COMPONENTS_STATES_TITLE })).toBeInTheDocument()
    expect(screen.getByText(FOR_A_MANAGER)).toBeInTheDocument()
    expect(screen.getByText(FOR_A_MEMBER)).toBeInTheDocument()
    expect(screen.getByText(COMPONENTS_FOCUS_NOTE)).toBeInTheDocument()
    // Each sample draws once its own surface has mounted: wait for the last of them.
    await waitFor(() => expect(screen.getAllByRole('heading', { name: STATE_TITLES[0] })).toHaveLength(2))
    await screen.findByRole('heading', { name: STATE_TITLES[11] })

    STATE_TITLES.slice(0, 9).forEach((title) => {
      expect(screen.getAllByRole('heading', { name: title })).toHaveLength(2)
    })
    STATE_TITLES.slice(9).forEach((title) => {
      expect(screen.getAllByRole('heading', { name: title })).toHaveLength(1)
    })
    expect(screen.getByRole('status', { name: /Being drafted/ })).toBeInTheDocument()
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
