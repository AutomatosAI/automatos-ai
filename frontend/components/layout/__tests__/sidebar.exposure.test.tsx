/**
 * PRD-222 W2·S1b (US-024), PRD-288 §9.4 — the classic rail shows what the workspace's plan shows.
 *
 * The plan's exposure used to be applied in the browser, over the rail's own list. Core applies
 * it now, before it serves the menu: a basic plan's menu has no Analytics and no Team Management,
 * a business plan's has both. The rail draws the served menu, so it shows exactly that, keeps the
 * ungated entries, and draws no entry at all before a menu is known (it never guesses one).
 */
import { describe, it, expect, vi, afterEach } from 'vitest'
import { render, screen, act } from '@testing-library/react'

vi.mock('next/navigation', () => ({ usePathname: () => '/chat' }))
// One stable object: a fresh one per render would be a new dependency on every render.
const icons = vi.hoisted(() => ({ data: {} }))
vi.mock('@/hooks/use-system-config-api', () => ({
  useSystemIcons: () => icons,
}))

import { Sidebar } from '../sidebar'
import { resetMenu, showMenu } from '@/lib/menu/store'
import { CORE_MENU, menuWithout } from '@/lib/menu/__tests__/menu-fixture'

describe('Sidebar — what the plan shows, as served (US-024)', () => {
  afterEach(() => {
    act(() => resetMenu())
  })

  it("a basic plan's menu: no Analytics, no Team Management, the ungated entries kept", () => {
    showMenu(menuWithout(CORE_MENU, ['analytics', 'team']))
    render(<Sidebar collapsed={false} onToggle={() => {}} />)

    expect(screen.queryByText('Analytics')).toBeNull()
    expect(screen.queryByText('Team Management')).toBeNull()
    // Ungated surfaces remain on the rail.
    expect(screen.getByText('Chat')).toBeInTheDocument()
    expect(screen.getByText('Command Centre')).toBeInTheDocument()
    expect(screen.getByText('Marketplace')).toBeInTheDocument()
  })

  it("a business plan's menu shows Analytics + Team Management", () => {
    showMenu(CORE_MENU)
    render(<Sidebar collapsed={false} onToggle={() => {}} />)

    expect(screen.getByText('Analytics')).toBeInTheDocument()
    expect(screen.getByText('Team Management')).toBeInTheDocument()
  })

  it('draws no entry before a menu is known, then the menu when it arrives', () => {
    const { container } = render(<Sidebar collapsed={false} onToggle={() => {}} />)
    expect(container.querySelectorAll('nav a')).toHaveLength(0)

    act(() => showMenu(CORE_MENU))
    expect(screen.getByText('Analytics')).toBeInTheDocument()
    expect(screen.getByText('Team Management')).toBeInTheDocument()
  })
})
