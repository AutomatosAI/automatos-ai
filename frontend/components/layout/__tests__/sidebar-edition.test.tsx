/**
 * PRD-288 §9.4 — the classic rail draws the menu core serves, and keeps everything it had.
 *
 * Before PRD-288 this file pinned the rail's own filters over its fixed list (PRD-233 S7: the
 * edition's list, not the role, hid Team and Workspace Admin locally; the plan exposure did not
 * hide Analytics there). Core applies those rules now, so each case pins the same outcome through
 * a served menu, and that the rail adds no filter of its own, in either edition.
 *
 * What stays the rail's own (§9.4, "Unchanged"): each core entry's classic icon and colour (a
 * module's entry takes the served icon and the default colour), an admin's own icon through the
 * served icon_key, the Chat History button, collapsing on click, and its own Docs and Settings
 * links at the foot (Settings for everyone). What changes: it says "Command Centre", and an entry
 * is active on its sub-pages through the one resolver; Settings is lit on every section address
 * (PRD-293 §4.4).
 */
import React from 'react'
import { describe, it, expect, vi, afterEach } from 'vitest'
import { render, screen, cleanup, fireEvent } from '@testing-library/react'
import { BarChart3, Box, Database, MessageCircle, Radar } from 'lucide-react'

import type { MenuDocument } from '@/lib/menu/types'
import { withSubEntryHrefs } from '../nav-sub-entries/__tests__/drawn-hrefs'
import { CORE_HREFS, CORE_MENU, menuWithModule, menuWithout } from '@/lib/menu/__tests__/menu-fixture'

// Dynamic imports transform the whole rail (framer-motion, lucide) on first use;
// under CI/parallel load that can exceed vitest's 5s default and a timed-out
// render would leak DOM into the next case. Generous budget + explicit cleanup.
vi.setConfig({ testTimeout: 30_000 })

const nav = vi.hoisted(() => ({ pathname: '/agents' }))
vi.mock('next/navigation', () => ({ usePathname: () => nav.pathname }))
// One stable object: a fresh one per render would be a new dependency on every render.
const icons = vi.hoisted(() => ({ data: {} as Record<string, string> }))
vi.mock('@/hooks/use-system-config-api', () => ({
  useSystemIcons: () => icons,
}))
vi.mock('@/components/shared', () => ({
  PremiumIcon: ({ name }: { name: string }) => <span data-testid="premium-icon" data-name={name} />,
}))

type Served = MenuDocument | 'failed'

async function renderSidebar(served: Served, edition: 'local' | 'saas' = 'saas', onToggle: (collapsed: boolean) => void = () => {}) {
  vi.stubEnv('NEXT_PUBLIC_AUTH_EDITION', edition)
  const store = await import('@/lib/menu/store')
  if (served === 'failed') store.markMenuFailed()
  else store.showMenu(served)
  const { Sidebar } = await import('../sidebar')
  return render(<Sidebar collapsed={false} onToggle={onToggle} />)
}

/** Every link on the rail, sub-entries included (PRD-291 §4.10: drawn under their entry, `hidden` while closed). */
function railHrefs(container: HTMLElement): string[] {
  return Array.from(container.querySelectorAll('nav a')).map((a) => a.getAttribute('href') ?? '')
}

function railIcon(container: HTMLElement, href: string): SVGElement | null {
  return container.querySelector(`nav a[href="${href}"] svg`)
}

/** What an icon draws (its shapes), to compare one icon with another. */
function shapesOf(Icon: typeof Box): string {
  return render(<Icon />).container.querySelector('svg')?.innerHTML ?? ''
}

afterEach(() => {
  cleanup()
  vi.unstubAllEnvs()
  vi.resetModules()
  nav.pathname = '/agents'
  icons.data = {}
})

describe('the classic rail draws the served menu', () => {
  it("draws core's entries in the served order, and says Command Centre", async () => {
    const { container } = await renderSidebar(CORE_MENU)
    expect(railHrefs(container)).toEqual(withSubEntryHrefs(CORE_HREFS))
    expect(screen.getByText('Command Center')).toBeInTheDocument()
    expect(screen.queryByText('Command Centre')).toBeNull()
    expect(screen.getByText('Team Management')).toBeInTheDocument()
    expect(screen.getByText('Workspace Admin')).toBeInTheDocument()
  })

  it("draws the local edition's menu as served (no Team, no Workspace Admin), keeping Analytics", async () => {
    const { container } = await renderSidebar(menuWithout(CORE_MENU, ['team', 'admin']), 'local')
    expect(railHrefs(container)).toEqual(withSubEntryHrefs(CORE_HREFS.filter((h) => h !== '/team' && h !== '/admin/workspaces')))
    expect(screen.getByText('Analytics')).toBeInTheDocument()
    expect(screen.queryByText('Team Management')).toBeNull()
    expect(screen.queryByText('Workspace Admin')).toBeNull()
  })

  it('applies no edition, role or plan filter of its own', async () => {
    const { container } = await renderSidebar(CORE_MENU, 'local')
    expect(railHrefs(container)).toEqual(withSubEntryHrefs(CORE_HREFS))
  })

  it('keeps each core entry\'s classic icon and colour, whatever icon the menu names', async () => {
    const { container } = await renderSidebar(CORE_MENU)
    expect(railIcon(container, '/chat')?.innerHTML).toBe(shapesOf(MessageCircle))
    expect(railIcon(container, '/chat')).toHaveClass('text-primary')
    expect(railIcon(container, '/command-center')?.innerHTML).toBe(shapesOf(Radar))
    expect(railIcon(container, '/command-center')).toHaveClass('text-[hsl(var(--info))]')
    expect(railIcon(container, '/documents')?.innerHTML).toBe(shapesOf(Database))
    expect(railIcon(container, '/documents')).toHaveClass('text-[hsl(var(--success))]')
    expect(railIcon(container, '/analytics')?.innerHTML).toBe(shapesOf(BarChart3))
    expect(railIcon(container, '/analytics')).toHaveClass('text-cyan-400')
  })

  it("draws a module's entry after core's, with the default icon and colour", async () => {
    const { container } = await renderSidebar(menuWithModule(CORE_MENU))
    expect(railHrefs(container)).toEqual([...withSubEntryHrefs(CORE_HREFS), '/m/automatos/example'])
    expect(screen.getByText('Example')).toBeInTheDocument()
    expect(railIcon(container, '/m/automatos/example')?.innerHTML).toBe(shapesOf(Box))
    expect(railIcon(container, '/m/automatos/example')).toHaveClass('text-muted-foreground')
  })

  it("draws an admin's own icon for an entry through its served icon_key, and for Settings", async () => {
    icons.data = { nav_chat: 'chat-premium.png', nav_settings: 'settings-premium.png' }
    const { container } = await renderSidebar(CORE_MENU)
    const premium = screen.getAllByTestId('premium-icon').map((el) => el.getAttribute('data-name'))
    expect(premium).toEqual(['chat-premium.png', 'settings-premium.png'])
    expect(railIcon(container, '/chat')).toBeNull()
  })

  it('marks an entry active on its sub-pages, and collapses on a click', async () => {
    nav.pathname = '/missions/7'
    const onToggle = vi.fn()
    const { container } = await renderSidebar(CORE_MENU, 'saas', onToggle)
    const assignments = container.querySelector('nav a[href="/assignments"]') as HTMLElement
    expect(assignments).toHaveClass('bg-primary/10')
    expect(container.querySelectorAll('nav a.bg-primary\\/10')).toHaveLength(1)
    fireEvent.click(assignments)
    expect(onToggle).toHaveBeenCalledWith(true)
  })

  it('offers the Chat History button on a chat page, and it asks for the history panel', async () => {
    nav.pathname = '/chat'
    const heard = vi.fn()
    window.addEventListener('automatos:chat-history-toggle', heard)
    await renderSidebar(CORE_MENU)
    fireEvent.click(screen.getByRole('button', { name: 'Toggle chat history' }))
    window.removeEventListener('automatos:chat-history-toggle', heard)
    expect(heard).toHaveBeenCalledTimes(1)
  })

  it('has no Chat History button away from chat', async () => {
    await renderSidebar(CORE_MENU)
    expect(screen.queryByRole('button', { name: 'Toggle chat history' })).toBeNull()
  })

  it('keeps its own Docs and Settings links at the foot, whatever the served footer holds', async () => {
    const { container } = await renderSidebar(menuWithout(CORE_MENU, ['settings', 'docs']))
    expect(container.querySelector('a[href="https://docs.automatos.app"]')).toHaveAttribute('target', '_blank')
    expect(container.querySelector('a[href="/settings"]')).not.toBeNull()
    expect(screen.getByText('Your profile, the workspace and the install')).toBeInTheDocument()
  })

  it.each(['/settings', '/settings/profile', '/settings/api-keys', '/settings/cloud-sync'])(
    'marks its Settings link active on %s (PRD-293 §4.4)',
    async (pathname) => {
      nav.pathname = pathname
      const { container } = await renderSidebar(CORE_MENU)
      expect(container.querySelector('a[href="/settings"]')).toHaveClass('bg-primary/10')
    },
  )

  it('leaves its Settings link unlit off Settings', async () => {
    nav.pathname = '/settings-elsewhere'
    const { container } = await renderSidebar(CORE_MENU)
    expect(container.querySelector('a[href="/settings"]')).not.toHaveClass('bg-primary/10')
  })

  it('says so and offers to try again when no menu could be loaded and none is kept', async () => {
    const { container } = await renderSidebar('failed')
    expect(railHrefs(container)).toEqual([])
    expect(screen.getByText('The menu could not be loaded.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument()
    expect(container.querySelector('a[href="/settings"]')).not.toBeNull()
  })
})
