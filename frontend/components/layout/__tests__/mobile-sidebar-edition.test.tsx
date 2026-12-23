/**
 * PRD-288 §9.4 — the classic phone menu draws the menu core serves, by its short labels.
 *
 * Before PRD-288 this file pinned the phone menu's own filters over its own fixed list, in its own
 * order (PRD-233 S7: Team dropped locally by the edition's list, Analytics kept). Core applies
 * those rules now, so each case pins the same outcome through a served menu. What changes on the
 * phone (§9.4): it takes the served order (Studio's), and shows Workspace Admin when the server
 * sends it. What stays its own: the short labels, each core entry's classic icon and colour, an
 * admin's own icons, the 48-pixel rows that close the sheet on a tap, and its Docs and Settings
 * links at the foot (Settings for every member, lit on every section address: PRD-293 §4.4).
 */
import React from 'react'
import { describe, it, expect, vi, afterEach } from 'vitest'
import { render, screen, cleanup, fireEvent } from '@testing-library/react'
import { Database } from 'lucide-react'

import type { MenuDocument } from '@/lib/menu/types'
import { withSubEntryHrefs } from '../nav-sub-entries/__tests__/drawn-hrefs'
import { AGENTS_CHILDREN, CMD_CHILDREN, CORE_HREFS, CORE_MENU, KB_CHILDREN, menuWithModule, menuWithout } from '@/lib/menu/__tests__/menu-fixture'

// Dynamic imports transform the whole rail (framer-motion, lucide) on first use;
// under CI/parallel load that can exceed vitest's 5s default and a timed-out
// render would leak DOM into the next case. Generous budget + explicit cleanup.
vi.setConfig({ testTimeout: 30_000 })

const nav = vi.hoisted(() => ({ pathname: '/chat' }))
vi.mock('next/navigation', () => ({ usePathname: () => nav.pathname }))
// One stable object: a fresh one per render would be a new dependency on every render.
const icons = vi.hoisted(() => ({ data: {} as Record<string, string> }))
vi.mock('@/hooks/use-system-config-api', () => ({
  useSystemIcons: () => icons,
}))
vi.mock('@/components/shared', () => ({
  PremiumIcon: ({ name }: { name: string }) => <span data-testid="premium-icon" data-name={name} />,
}))

const roleRef = vi.hoisted(() => ({ current: { systemRole: 'super_admin', isAdmin: true } }))
vi.mock('@/contexts/role-context', () => ({
  useSystemRole: () => roleRef.current,
}))

const SHORT_LABELS = [
  'Chat', 'Command Center', 'Assignments', 'Deliverables',
  'Agents', 'Tools', 'Knowledge', 'Marketplace',
  'Team', 'Analytics', 'Workspace Admin',
]

type Served = MenuDocument | 'failed'

async function renderMobile(served: Served, edition: 'local' | 'saas' = 'saas', onNavigate: () => void = () => {}) {
  vi.stubEnv('NEXT_PUBLIC_AUTH_EDITION', edition)
  const store = await import('@/lib/menu/store')
  if (served === 'failed') store.markMenuFailed()
  else store.showMenu(served)
  const { MobileSidebar } = await import('../mobile-sidebar')
  return render(<MobileSidebar onNavigate={onNavigate} />)
}

/** Every link in the menu, sub-entries included (PRD-291 §4.10: drawn under their entry, `hidden` while closed). */
function railHrefs(container: HTMLElement): string[] {
  return Array.from(container.querySelectorAll('nav a')).map((a) => a.getAttribute('href') ?? '')
}

/** The label each row shows: an entry's first line, or a sub-entry's one label (PRD-291 §4.10). */
function rowLabels(container: HTMLElement): string[] {
  return Array.from(container.querySelectorAll('nav a')).map((a) => (a.querySelector('p') ?? a).textContent ?? '')
}

/** SHORT_LABELS with the sub-entries' labels under Command Centre (PRD-292 §4.3), Agents and Knowledge, as the menu now draws them. */
const ROW_LABELS = SHORT_LABELS.flatMap((label) => {
  if (label === 'Command Center') return [label, ...CMD_CHILDREN.map((child) => child.label)]
  if (label === 'Agents') return [label, ...AGENTS_CHILDREN.map((child) => child.label)]
  if (label === 'Knowledge') return [label, ...KB_CHILDREN.map((child) => child.label)]
  return [label]
})

afterEach(() => {
  cleanup()
  vi.unstubAllEnvs()
  vi.resetModules()
  nav.pathname = '/chat'
  icons.data = {}
  roleRef.current = { systemRole: 'super_admin', isAdmin: true }
})

describe('the classic phone menu draws the served menu', () => {
  it('takes the served order and shows each entry by its short label, Workspace Admin included', async () => {
    const { container } = await renderMobile(CORE_MENU)
    expect(railHrefs(container)).toEqual(withSubEntryHrefs(CORE_HREFS))
    expect(rowLabels(container)).toEqual(ROW_LABELS)
    expect(screen.queryByText('Knowledge Base')).toBeNull()
  })

  it("draws the local edition's menu as served (no Team, no Workspace Admin), keeping Analytics", async () => {
    const { container } = await renderMobile(menuWithout(CORE_MENU, ['team', 'admin']), 'local')
    expect(railHrefs(container)).toEqual(withSubEntryHrefs(CORE_HREFS.filter((h) => h !== '/team' && h !== '/admin/workspaces')))
    expect(screen.getByText('Analytics')).toBeInTheDocument()
    expect(screen.queryByText('Team')).toBeNull()
  })

  it('applies no edition, role or plan filter of its own', async () => {
    roleRef.current = { systemRole: 'user', isAdmin: false }
    const { container } = await renderMobile(CORE_MENU, 'local')
    expect(railHrefs(container)).toEqual(withSubEntryHrefs(CORE_HREFS))
  })

  it("keeps each core entry's classic icon and colour, and gives a module's entry its short label", async () => {
    const { container } = await renderMobile(menuWithModule(CORE_MENU))
    const kb = container.querySelector('nav a[href="/documents"] svg')
    expect(kb?.innerHTML).toBe(render(<Database />).container.querySelector('svg')?.innerHTML)
    expect(kb).toHaveClass('w-5', 'h-5', 'text-[hsl(var(--success))]')
    expect(railHrefs(container)[railHrefs(container).length - 1]).toBe('/m/automatos/example')
    expect(screen.getByText('Example')).toBeInTheDocument()
  })

  it('marks an entry active on its sub-pages, and closes the sheet on a tap', async () => {
    nav.pathname = '/deliverables/explorer'
    const onNavigate = vi.fn()
    const { container } = await renderMobile(CORE_MENU, 'saas', onNavigate)
    const deliverables = container.querySelector('nav a[href="/deliverables"]') as HTMLElement
    expect(deliverables).toHaveClass('bg-primary/10', 'min-h-[48px]')
    expect(container.querySelectorAll('nav a.bg-primary\\/10')).toHaveLength(1)
    fireEvent.click(deliverables)
    expect(onNavigate).toHaveBeenCalledTimes(1)
  })

  it("keeps its own Docs and Settings links, Settings for every member (PRD-293 §4.4)", async () => {
    const { container } = await renderMobile(menuWithout(CORE_MENU, ['settings', 'docs']))
    expect(container.querySelector('a[href="https://docs.automatos.app"]')).not.toBeNull()
    expect(container.querySelector('a[href="/settings"]')).not.toBeNull()
    cleanup()
    roleRef.current = { systemRole: 'user', isAdmin: false }
    const member = await renderMobile(CORE_MENU)
    expect(member.container.querySelector('a[href="/settings"]')).not.toBeNull()
    expect(member.container.querySelector('a[href="https://docs.automatos.app"]')).not.toBeNull()
  })

  it.each(['/settings', '/settings/notifications', '/settings/phones-devices', '/settings/about'])(
    'marks its Settings link active on %s, and closes the sheet on a tap',
    async (pathname) => {
      nav.pathname = pathname
      const onNavigate = vi.fn()
      const { container } = await renderMobile(CORE_MENU, 'saas', onNavigate)
      const settings = container.querySelector('a[href="/settings"]') as HTMLElement
      expect(settings).toHaveClass('bg-primary/10', 'min-h-[48px]')
      fireEvent.click(settings)
      expect(onNavigate).toHaveBeenCalledTimes(1)
    },
  )

  it('leaves its Settings link unlit away from Settings', async () => {
    nav.pathname = '/chat'
    const { container } = await renderMobile(CORE_MENU)
    expect(container.querySelector('a[href="/settings"]')).not.toHaveClass('bg-primary/10')
  })

  it("draws an admin's own icon for an entry through its served icon_key", async () => {
    icons.data = { nav_knowledge: 'knowledge-premium.png' }
    const { container } = await renderMobile(CORE_MENU)
    expect(container.querySelector('nav a[href="/documents"] svg')).toBeNull()
    expect(screen.getAllByTestId('premium-icon').map((el) => el.getAttribute('data-name'))).toEqual(['knowledge-premium.png'])
  })

  it('says so and offers to try again when no menu could be loaded and none is kept', async () => {
    const { container } = await renderMobile('failed')
    expect(railHrefs(container)).toEqual([])
    expect(screen.getByText('The menu could not be loaded.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Try again' })).toHaveClass('min-h-[48px]')
  })
})
