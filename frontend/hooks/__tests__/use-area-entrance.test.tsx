/**
 * PRD-291 §4.10 — an area's entrance plays when the person arrives (a load, or a move from another area or from a
 * page of none) and not on a move between the area's own pages (use-area-entrance.ts). A move is drawn as Next draws
 * it: the new page renders while the old one is still mounted, then the old one goes.
 */
import React from 'react'
import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { useAreaEntrance } from '../use-area-entrance'

const AGENTS = 'agent-management'
const KNOWLEDGE = 'knowledge-base'

/** A page of `area`, or of none; it shows whether its entrance plays. */
function Page({ area }: { area: string | null }) {
  return area === null ? <p data-testid="page">none</p> : <AreaPage area={area} />
}

function AreaPage({ area }: { area: string }) {
  const plays = useAreaEntrance(area)
  return <p data-testid="page">{plays ? 'plays' : 'skipped'}</p>
}

/** The app with one page on screen; `moveTo` draws the next page in its place, as a navigation does. */
function openApp(first: { key: string; area: string | null }) {
  const view = render(<Page key={first.key} area={first.area} />)
  return {
    entrance: () => view.getByTestId('page').textContent,
    moveTo: (next: { key: string; area: string | null }) => view.rerender(<Page key={next.key} area={next.area} />),
  }
}

afterEach(cleanup)

describe('useAreaEntrance', () => {
  it('plays on a load', () => {
    expect(openApp({ key: 'roster', area: AGENTS }).entrance()).toBe('plays')
  })

  it("is skipped on a move between the area's own pages, and keeps its answer while the page stays", () => {
    const app = openApp({ key: 'roster', area: AGENTS })
    app.moveTo({ key: 'org-chart', area: AGENTS })
    expect(app.entrance()).toBe('skipped')
    app.moveTo({ key: 'org-chart', area: AGENTS })
    expect(app.entrance()).toBe('skipped')
    app.moveTo({ key: 'skills', area: AGENTS })
    expect(app.entrance()).toBe('skipped')
  })

  it('plays on arriving from another area, and again on coming back', () => {
    const app = openApp({ key: 'documents', area: KNOWLEDGE })
    app.moveTo({ key: 'database', area: KNOWLEDGE })
    expect(app.entrance()).toBe('skipped')
    app.moveTo({ key: 'roster', area: AGENTS })
    expect(app.entrance()).toBe('plays')
    app.moveTo({ key: 'memory', area: KNOWLEDGE })
    expect(app.entrance()).toBe('plays')
  })

  it('plays on arriving from a page of no area', () => {
    const app = openApp({ key: 'roster', area: AGENTS })
    app.moveTo({ key: 'chat', area: null })
    app.moveTo({ key: 'org-chart', area: AGENTS })
    expect(app.entrance()).toBe('plays')
  })

  it('plays again after every page has gone (the app closed and opened)', () => {
    openApp({ key: 'roster', area: AGENTS })
    cleanup()
    expect(openApp({ key: 'roster', area: AGENTS }).entrance()).toBe('plays')
  })
})
