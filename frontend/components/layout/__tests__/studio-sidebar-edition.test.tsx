/**
 * PRD-288 §9.4 — Studio's sidebar draws the menu core serves, and nothing else.
 *
 * Before PRD-288 this file pinned the browser's own filters over the fixed list (PRD-233 S7's
 * edition list, PRD-244 W0's admin gate, US-024's plan exposure). Core applies those rules now and
 * serves the result, so each case pins the same outcome through a served menu: whatever is served
 * is drawn, in order, in its groups, and nothing that is not served is drawn — not even in the
 * local edition, where the browser once dropped Team itself. A module's section is one more group,
 * with the default icon. Before a menu is known nothing is drawn; when none could be loaded the
 * rail says so and offers to try again.
 */
import React from 'react'
import { describe, it, expect, vi, afterEach } from 'vitest'
import { render, screen, cleanup, fireEvent, within } from '@testing-library/react'
import { Box } from 'lucide-react'

import type { MenuDocument } from '@/lib/menu/types'
import { withSubEntryHrefs } from '../nav-sub-entries/__tests__/drawn-hrefs'
import { CORE_HREFS, CORE_MENU, MODULE_SECTION, menuWithModule, menuWithout } from '@/lib/menu/__tests__/menu-fixture'

// Dynamic imports transform the whole rail (lucide) on first use; under CI/parallel load that can
// exceed vitest's 5s default and a timed-out render would leak DOM into the next case. Generous
// budget + explicit cleanup.
vi.setConfig({ testTimeout: 30_000 })

const nav = vi.hoisted(() => ({ pathname: '/chat' }))
vi.mock('next/navigation', () => ({ usePathname: () => nav.pathname }))
// PRD-292 §4.4: on a Command Centre page its group opens and reads its sub-entries' counts; here
// those reads are still loading, so no count is drawn and no query client is needed.
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => ({ data: undefined, isError: false }) }))
vi.mock('@/hooks/use-watches-api', () => ({ useWatches: () => ({ data: undefined, isError: false }) }))
vi.mock('@/hooks/use-approval-grants', () => ({ useQuestions: () => ({ data: undefined, isError: false }) }))

type Served = MenuDocument | 'failed' | null

interface RenderOptions {
  readonly edition?: 'local' | 'saas'
  readonly collapsed?: boolean
  readonly alerts?: Record<string, string | number>
  readonly retry?: () => void
}

/** Studio's sidebar under `edition`, with `served` in the menu store (null: none known yet). */
async function renderStudio(served: Served, { edition = 'saas', collapsed, alerts, retry }: RenderOptions = {}) {
  vi.stubEnv('NEXT_PUBLIC_AUTH_EDITION', edition)
  const store = await import('@/lib/menu/store')
  if (served === 'failed') store.markMenuFailed()
  else if (served !== null) store.showMenu(served)
  if (retry) store.setMenuRetry(retry)
  const { StudioSidebar } = await import('../studio-sidebar')
  return render(<StudioSidebar collapsed={collapsed} alerts={alerts} />)
}

/** Every link in the menu, sub-entries included (PRD-291 §4.10: drawn under their entry, `hidden` while closed). */
function railHrefs(container: HTMLElement): string[] {
  return Array.from(container.querySelectorAll('nav a')).map((a) => a.getAttribute('href') ?? '')
}

function groupHeadings(container: HTMLElement): string[] {
  return Array.from(container.querySelectorAll('nav .sh-group')).map((g) => g.textContent ?? '')
}

/** What an icon draws (its shapes), to compare one icon with another. */
function iconShapes(svg: Element | null | undefined): string {
  return svg?.innerHTML ?? ''
}

afterEach(() => {
  cleanup()
  vi.unstubAllEnvs()
  vi.resetModules()
  nav.pathname = '/chat'
})

describe("Studio's sidebar draws the served menu", () => {
  it("draws core's eleven entries in the served order, under the served group headings, with the footer", async () => {
    const { container } = await renderStudio(CORE_MENU)
    expect(railHrefs(container)).toEqual(withSubEntryHrefs(CORE_HREFS))
    expect(groupHeadings(container)).toEqual(['OPERATIONS', 'WORKFORCE', 'WORKSPACE'])
    expect(screen.getByText('Command Centre')).toBeInTheDocument()
    const docs = container.querySelector('a[href="https://docs.automatos.app"]')
    expect(docs).toHaveAttribute('target', '_blank')
    expect(docs).toHaveAttribute('rel', 'noopener noreferrer')
    expect(container.querySelector('.sh-footer a[href="/settings"]')).not.toBeNull()
  })

  it('draws nothing it is not served: a member sees no Workspace Admin, and Settings (PRD-293 §4.4)', async () => {
    const { container } = await renderStudio(menuWithout(CORE_MENU, ['admin']))
    expect(railHrefs(container)).toEqual(withSubEntryHrefs(CORE_HREFS.filter((h) => h !== '/admin/workspaces')))
    expect(screen.queryByText('Workspace Admin')).toBeNull()
    expect(container.querySelector('.sh-footer a[href="/settings"]')).not.toBeNull()
    expect(container.querySelector('a[href="https://docs.automatos.app"]')).not.toBeNull()
  })

  it('draws no footer entry it is not served', async () => {
    const { container } = await renderStudio(menuWithout(CORE_MENU, ['settings']))
    expect(container.querySelector('a[href="/settings"]')).toBeNull()
    expect(container.querySelector('a[href="https://docs.automatos.app"]')).not.toBeNull()
  })

  it("draws the local edition's menu as served (no Team, no Workspace Admin), keeping Analytics", async () => {
    const { container } = await renderStudio(menuWithout(CORE_MENU, ['team', 'admin']), { edition: 'local' })
    expect(railHrefs(container)).toEqual(withSubEntryHrefs(CORE_HREFS.filter((h) => h !== '/team' && h !== '/admin/workspaces')))
    expect(screen.getByText('Analytics')).toBeInTheDocument()
    expect(container.querySelector('a[href="/settings"]')).not.toBeNull()
  })

  it('applies no edition, role or plan filter of its own: a served entry is drawn even in the local edition', async () => {
    const { container } = await renderStudio(CORE_MENU, { edition: 'local' })
    expect(railHrefs(container)).toEqual(withSubEntryHrefs(CORE_HREFS))
  })

  it("draws a module's section as one more group after core's, its entry with the default icon", async () => {
    const { container } = await renderStudio(menuWithModule(CORE_MENU))
    expect(groupHeadings(container)).toEqual(['OPERATIONS', 'WORKFORCE', 'WORKSPACE', MODULE_SECTION.label])
    expect(railHrefs(container)).toEqual([...withSubEntryHrefs(CORE_HREFS), '/m/automatos/example'])
    const groups = container.querySelectorAll('nav > div')
    const moduleGroup = groups[groups.length - 1] as HTMLElement
    const link = within(moduleGroup).getByRole('link', { name: 'Example' })
    expect(link).toHaveAttribute('href', '/m/automatos/example')
    const expected = render(<Box className="sh-ic" strokeWidth={1.6} />).container.querySelector('svg')
    expect(iconShapes(link.querySelector('svg'))).toBe(iconShapes(expected))
  })

  it('marks the entry the path belongs to through the served match prefixes', async () => {
    nav.pathname = '/activity/execution/42'
    const { container } = await renderStudio(CORE_MENU)
    const current = container.querySelectorAll('[aria-current="page"]')
    expect(current).toHaveLength(1)
    expect(current[0]).toHaveAttribute('href', '/command-center')
    expect(current[0]).toHaveClass('sh-item', 'active')
  })

  it.each(['/settings/profile', '/settings/api-keys', '/settings/cloud-sync'])(
    'marks Settings active on its section %s',
    async (pathname) => {
      nav.pathname = pathname
      const { container } = await renderStudio(CORE_MENU)
      expect(container.querySelector('a[href="/settings"]')).toHaveAttribute('aria-current', 'page')
    },
  )

  it("shows an entry's alert badge", async () => {
    const { container } = await renderStudio(CORE_MENU, { alerts: { assign: 3, cmd: '!' } })
    expect(within(container.querySelector('a[href="/assignments"]') as HTMLElement).getByText('3')).toHaveClass('sh-ct')
    expect(within(container.querySelector('a[href="/command-center"]') as HTMLElement).getByText('!')).toHaveClass('sh-ct', 'alert')
  })

  it('collapsed: a rule for each group, no labels, the label as each icon\'s title', async () => {
    const { container } = await renderStudio(CORE_MENU, { collapsed: true })
    expect(container.querySelectorAll('nav .sh-group')).toHaveLength(0)
    expect(container.querySelectorAll('nav .sh-group-rule')).toHaveLength(3)
    expect(screen.queryByText('Chat')).toBeNull()
    expect(container.querySelector('a[href="/chat"]')).toHaveAttribute('title', 'Chat')
  })

  it('draws no entry before a menu is known, and no failure either', async () => {
    const { container } = await renderStudio(null)
    expect(railHrefs(container)).toEqual([])
    expect(screen.queryByText('The menu could not be loaded.')).toBeNull()
    expect(screen.getByRole('group', { name: 'Current workspace' })).toBeInTheDocument()
  })

  it('says so and offers to try again when no menu could be loaded and none is kept', async () => {
    const retry = vi.fn()
    const { container } = await renderStudio('failed', { retry })
    expect(railHrefs(container)).toEqual([])
    expect(screen.getByText('The menu could not be loaded.')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(retry).toHaveBeenCalledTimes(1)
  })
})
