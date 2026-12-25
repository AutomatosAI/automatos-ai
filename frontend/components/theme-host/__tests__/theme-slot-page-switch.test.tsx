/**
 * PRD-261 (P260-FX-22, M21) — where ThemeSlotPage puts focus when an installed theme's screen takes the place of the
 * core's note: on the screen's heading, once it renders. A page that never showed the note leaves focus alone.
 */
import React from 'react'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { SlotId } from '@/lib/theme-host/registry-types'
import type { ThemeHostStatus } from '@/lib/theme-host/types'

vi.mock('@/hooks/use-studio-theme', () => ({
  useIsStudio: () => true,
  useActiveTheme: () => null,
  useThemeLayout: () => 'theme',
}))
vi.mock('@/components/layout/main-layout', () => ({
  MainLayout: ({ children }: { children: React.ReactNode }) => <div data-testid="main-layout">{children}</div>,
}))

import { ThemeHostContext, type ThemeHostContextValue } from '../theme-host-context'
import { ThemeSlotPage } from '../theme-slot-page'

/** The mark the theme's screen puts on its h1 (a theme's own; the core's is THEME_HEADING_SELECTOR). */
const HEADING_SELECTOR = '[data-test-screen-heading]'

function InstalledLookEditor() {
  return (
    <h1 tabIndex={-1} data-test-screen-heading>
      Make it yours.
    </h1>
  )
}

function Frame({ children }: { children?: React.ReactNode }) {
  return <>{children}</>
}

/** The theme host as its provider gives it for an installed theme with a look editor. */
function installedHost(status: ThemeHostStatus): ThemeHostContextValue {
  const active = status === 'active'
  return {
    status,
    reason: null,
    frame: active ? Frame : null,
    slots: active ? new Map<SlotId, unknown>([['lookEditor@1', InstalledLookEditor]]) : null,
    reportRenderFailure: vi.fn(),
  }
}

function page(status: ThemeHostStatus) {
  return (
    <ThemeHostContext.Provider value={installedHost(status)}>
      <ThemeSlotPage
        slot="lookEditor@1"
        note={<p>This style has no look to edit.</p>}
        narrowNote={<p>It opens on a wider screen.</p>}
        headingSelector={HEADING_SELECTOR}
      />
    </ThemeHostContext.Provider>
  )
}

const heading = () => screen.getByRole('heading', { level: 1, name: 'Make it yours.' })

afterEach(cleanup)

describe("ThemeSlotPage when an installed theme's screen takes the note's place", () => {
  it('waits for the host to load the theme, then focuses the heading', () => {
    const { rerender } = render(page('off'))
    expect(screen.getByText('This style has no look to edit.')).toBeInTheDocument()
    rerender(page('loading'))
    expect(screen.queryByRole('heading')).not.toBeInTheDocument()
    expect(document.activeElement).toBe(document.body)
    rerender(page('active'))
    expect(heading()).toHaveFocus()
  })

  it('a page that never showed the note leaves focus where it is', () => {
    render(page('active'))
    expect(heading()).not.toHaveFocus()
    expect(document.activeElement).toBe(document.body)
  })
})
