/**
 * PRD-300 US-208, US-210 — the one thing a screen mounts. A server render draws the loading look and no tile (and
 * does not throw); in the browser the tiles draw; a message the library refuses draws one sentence, from the
 * labels, and nothing else. `DraftingTiles` draws placeholders with no label and no count.
 *
 * next/dynamic is the bundler's: here it hands back the live surface itself, so what loads in the browser is what
 * the test draws.
 */
import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { renderToString } from 'react-dom/server'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { BEING_DRAFTED, LOADING_DASHBOARD, SURFACE_REFUSED } from '@/lib/dashboards/labels'

import { heading, sampleMessage } from '../components-page/sample-parts'
import { statSample } from '../components-page/sample-components'
import { DashboardSurface } from '../dashboard-surface'
import { DraftingTiles } from '../drafting-tiles'
import { MANAGER, NOW, fixClock } from './tile-fixtures'

vi.mock('next/dynamic', async () => {
  const live = await import('../live-surface')
  return { default: () => live.LiveSurface }
})

fixClock()

afterEach(cleanup)

const TILE = 'Orders this week'

describe('DashboardSurface', () => {
  it('renders on the server without throwing, drawing the loading look and no tile', () => {
    const html = renderToString(<DashboardSurface messages={[statSample(NOW)]} tile={MANAGER} />)
    expect(html).toContain(LOADING_DASHBOARD)
    expect(html).not.toContain(TILE)
    expect(html).not.toContain('<section')
  })

  it('draws the tiles once mounted in the browser', async () => {
    render(<DashboardSurface messages={[statSample(NOW)]} tile={MANAGER} />)
    expect(await screen.findByRole('region', { name: TILE })).toBeInTheDocument()
    expect(screen.queryByRole('status', { name: LOADING_DASHBOARD })).toBeNull()
  })

  it('draws one sentence and nothing else for a message the library refuses, and tells the page', async () => {
    const onProblem = vi.fn()
    const refused = sampleMessage('sample_refused', ['title', 'gauge'], [
      heading('title', 'A dashboard with a gauge'),
      { id: 'gauge', component: 'Gauge', label: 'Speed' },
    ], {})
    render(<DashboardSurface messages={[refused]} tile={MANAGER} onProblem={onProblem} />)

    expect(await screen.findByRole('alert')).toHaveTextContent(SURFACE_REFUSED)
    await waitFor(() => expect(onProblem).toHaveBeenCalledWith(SURFACE_REFUSED))
    expect(screen.queryByText('A dashboard with a gauge')).toBeNull()
    expect(screen.queryByRole('region')).toBeNull()
  })

  it('draws nothing for no messages', async () => {
    const { container } = render(<DashboardSurface messages={[]} tile={MANAGER} />)
    await waitFor(() => expect(screen.queryByRole('status', { name: LOADING_DASHBOARD })).toBeNull())
    expect(screen.queryByRole('region')).toBeNull()
    expect(screen.queryByRole('alert')).toBeNull()
    expect(container.textContent).toBe('')
  })
})

describe('DraftingTiles', () => {
  it('draws placeholders marked Being drafted, with no label, no count and no menu', () => {
    render(<DraftingTiles />)
    const drafting = screen.getByRole('status', { name: BEING_DRAFTED })
    expect(drafting).toHaveAttribute('aria-busy', 'true')
    expect((drafting.textContent ?? '').split(BEING_DRAFTED).join('')).toBe('')
    expect(screen.queryByRole('button')).toBeNull()
    expect(screen.queryByRole('region')).toBeNull()
  })
})
