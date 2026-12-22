/**
 * PRD-246 follow-up — below 1024 the Studio pages render inside the classic chrome,
 * and they are built for the Studio shell's contract: a definite-height column they
 * fill and scroll inside. `fullBleed` must mean the same thing here (Gerard's phone
 * pass, 2026-09-18: the chat shell measured 65px tall and nothing scrolled).
 */
import React from 'react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('next/navigation', () => ({ usePathname: () => '/chat', useRouter: () => ({ push: vi.fn(), replace: vi.fn() }) }))
vi.mock('framer-motion', () => ({
  motion: { div: ({ children, className }: { children?: React.ReactNode; className?: string }) => <div className={className}>{children}</div> },
}))
vi.mock('../sidebar', () => ({ Sidebar: () => null }))
vi.mock('../mobile-sidebar', () => ({ MobileSidebar: () => null }))
vi.mock('../header', () => ({
  Header: ({ onMenuClick }: { onMenuClick?: () => void }) => (
    <header data-testid="phone-header">
      <button type="button" onClick={onMenuClick}>Open menu</button>
    </header>
  ),
}))
vi.mock('../studio-sidebar', () => ({
  StudioSidebar: ({ onNavigate }: { onNavigate?: () => void }) => (
    <aside data-testid="studio-rail">
      <button type="button" onClick={onNavigate}>Settings</button>
    </aside>
  ),
}))
vi.mock('../studio-header', () => ({ StudioHeader: () => null }))
vi.mock('../../chatbot/chat-widget', () => ({ AutoWidget: () => null }))
vi.mock('@/components/ui/sheet', () => ({
  Sheet: ({ open, children }: { open?: boolean; children?: React.ReactNode }) => (open ? <div data-testid="mobile-sheet">{children}</div> : null),
  SheetContent: ({ children }: { children?: React.ReactNode }) => <div>{children}</div>,
}))
vi.mock('@/hooks/use-mobile', () => ({ useIsTabletOrBelow: () => true, useIsMobile: () => true }))
// Not a theme, so the core's chrome (P260-FX-25, PRD-261 A-02b: useThemeLayout is MainLayout's width source for a theme).
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => true, useActiveTheme: () => null, useThemeLayout: () => 'fallback' }))

import { MainLayout } from '../main-layout'

afterEach(cleanup)

describe('MainLayout on a phone (Studio style, classic chrome)', () => {
  it('fullBleed: a definite-height column the page fills and scrolls inside', () => {
    const { container } = render(
      <MainLayout fullBleed>
        <div data-testid="page" />
      </MainLayout>,
    )
    const main = container.querySelector('main[data-bleed="phone"]')
    expect(main).not.toBeNull()
    expect(main!.className).toContain('flex-1')
    expect(main!.className).toContain('min-h-0')
    expect(main!.className).not.toContain('px-4')
    expect(container.firstElementChild!.className).toContain('h-[100dvh]')
  })

  it('a framed page keeps the padded, document-scrolling main', () => {
    const { container } = render(
      <MainLayout>
        <div data-testid="page" />
      </MainLayout>,
    )
    const main = container.querySelector('main')!
    expect(main.getAttribute('data-bleed')).toBeNull()
    expect(main.className).toContain('px-4')
    expect(container.firstElementChild!.className).toContain('min-h-screen')
  })

  it('closes the Studio mobile navigation sheet when a link invokes onNavigate', () => {
    render(
      <MainLayout fullBleed>
        <div data-testid="page" />
      </MainLayout>,
    )
    expect(screen.queryByTestId('mobile-sheet')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Open menu' }))
    expect(screen.getByTestId('mobile-sheet')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }))
    expect(screen.queryByTestId('mobile-sheet')).toBeNull()
  })
})
