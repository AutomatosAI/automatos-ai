import React from 'react'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ThemeHostContextValue } from '@/components/theme-host/theme-host-context'
import type { ThemeLayout } from '@/lib/theme-host/registry-types'
import type { FrameProps } from '@/lib/theme-host/types'

const env = vi.hoisted(() => ({
  tabletOrBelow: false,
  isStudio: true,
  themeLayout: 'fallback' as ThemeLayout,
  host: null as ThemeHostContextValue | null,
}))

vi.mock('next/navigation', () => ({
  usePathname: () => '/agents',
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
}))
vi.mock('framer-motion', () => ({
  motion: {
    div: ({ children, className }: { children?: React.ReactNode; className?: string }) => (
      <div className={className}>{children}</div>
    ),
  },
}))
vi.mock('../sidebar', () => ({
  Sidebar: () => (
    <aside data-testid="classic-sidebar">
      <a href="#sidebar-nav">Sidebar link</a>
    </aside>
  ),
}))
vi.mock('../mobile-sidebar', () => ({ MobileSidebar: () => null }))
vi.mock('../header', () => ({
  Header: ({ onMenuClick }: { onMenuClick?: () => void }) => (
    <header data-testid="classic-header">
      <button type="button" onClick={onMenuClick}>
        Toggle menu
      </button>
    </header>
  ),
}))
vi.mock('../studio-sidebar', () => ({
  StudioSidebar: () => (
    <aside data-testid="studio-rail">
      <a href="#rail-nav">Rail link</a>
    </aside>
  ),
}))
vi.mock('../studio-header', () => ({
  StudioHeader: () => (
    <header data-testid="studio-header">
      <button type="button">Search</button>
    </header>
  ),
}))
vi.mock('../../chatbot/chat-widget', () => ({ AutoWidget: () => null }))
vi.mock('@/components/ui/sheet', () => ({
  Sheet: ({ open, children }: { open?: boolean; children?: React.ReactNode }) =>
    open ? <div data-testid="mobile-sheet">{children}</div> : null,
  SheetContent: ({ children }: { children?: React.ReactNode }) => <div>{children}</div>,
}))
vi.mock('@/hooks/use-mobile', () => ({
  useIsTabletOrBelow: () => env.tabletOrBelow,
  useIsMobile: () => env.tabletOrBelow,
}))
vi.mock('@/hooks/use-studio-theme', () => ({
  useIsStudio: () => env.isStudio,
  useActiveTheme: () => null,
  useThemeLayout: () => env.themeLayout,
}))

import { ThemeHostContext } from '@/components/theme-host/theme-host-context'

import { MainLayout } from '../main-layout'
import { MAIN_CONTENT_ID, SkipLink } from '../skip-link'

const FOCUSABLE_SELECTOR = 'a[href], button:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex="-1"])'

function ThemeChromeFrame({ children }: FrameProps) {
  return (
    <div data-testid="theme-frame">
      <nav>
        <a href="#theme-nav">Theme nav</a>
      </nav>
      {children}
    </div>
  )
}

function renderMainLayout(props: { fullBleed?: boolean } = {}) {
  const tree = (
    <MainLayout {...props}>
      <div data-testid="page-content">
        <button type="button">Page action</button>
      </div>
    </MainLayout>
  )
  return render(
    env.host === null ? tree : <ThemeHostContext.Provider value={env.host}>{tree}</ThemeHostContext.Provider>,
  )
}

function expectSkipLinkAndSingleTarget(container: HTMLElement, expectedTagName: string) {
  const skipLink = screen.getByRole('link', { name: 'Skip to main content' })
  expect(skipLink).toHaveAttribute('href', `#${MAIN_CONTENT_ID}`)

  const focusables = container.querySelectorAll(FOCUSABLE_SELECTOR)
  expect(focusables[0]).toBe(skipLink)

  const targets = container.querySelectorAll(`#${MAIN_CONTENT_ID}`)
  expect(targets).toHaveLength(1)

  const target = targets[0] as HTMLElement
  expect(target.tagName).toBe(expectedTagName)
  expect(target).toHaveAttribute('tabindex', '-1')
  expect(target).toContainElement(screen.getByTestId('page-content'))

  target.focus()
  expect(document.activeElement).toBe(target)
  return { skipLink, target }
}

afterEach(() => {
  cleanup()
  env.tabletOrBelow = false
  env.isStudio = true
  env.themeLayout = 'fallback'
  env.host = null
})

describe('SkipLink component', () => {
  it('renders sr-only by default, reveals on focus above sticky headers, and supports custom targetId', () => {
    render(<SkipLink targetId="custom-target">Jump to workspace</SkipLink>)
    const link = screen.getByRole('link', { name: 'Jump to workspace' })
    expect(link).toHaveAttribute('href', '#custom-target')
    expect(link.className).toContain('sr-only')
    expect(link.className).toContain('focus:not-sr-only')
    expect(link.className).toContain('focus:z-[100]')
  })
})

describe('MainLayout skip link — StudioDesktopShell', () => {
  it('places SkipLink before navigation chrome and focuses main in standard mode', () => {
    const { container } = renderMainLayout()
    const { target } = expectSkipLinkAndSingleTarget(container, 'MAIN')
    expect(target.className).toContain('px-4')
  })

  it('places SkipLink before navigation chrome and focuses main in fullBleed mode', () => {
    const { container } = renderMainLayout({ fullBleed: true })
    const { target } = expectSkipLinkAndSingleTarget(container, 'MAIN')
    expect(target.className).toContain('sh-fullbleed')
    expect(target.className).toContain('flex-1')
    expect(target.className).toContain('min-h-0')
  })
})

describe('MainLayout skip link — ClassicShell', () => {
  it('places SkipLink before Sidebar and Header on desktop', () => {
    env.isStudio = false
    env.tabletOrBelow = false
    const { container } = renderMainLayout()
    const { target } = expectSkipLinkAndSingleTarget(container, 'MAIN')
    expect(target.className).toContain('px-4')
  })

  it('places SkipLink before Header on phone in standard and fullBleed modes', () => {
    env.isStudio = true
    env.tabletOrBelow = true
    const { container } = renderMainLayout({ fullBleed: true })
    const { target } = expectSkipLinkAndSingleTarget(container, 'MAIN')
    expect(target).toHaveAttribute('data-bleed', 'phone')
    expect(target.className).toContain('flex-1')
    expect(target.className).toContain('min-h-0')
  })
})

describe('MainLayout skip link — ThemeFrameSlot', () => {
  it('renders SkipLink before the theme frame and wraps page content in a focusable target', () => {
    env.themeLayout = 'theme'
    env.host = { status: 'active', reason: null, frame: ThemeChromeFrame, slots: null, reportRenderFailure: vi.fn() }
    const { container } = renderMainLayout()
    const { target } = expectSkipLinkAndSingleTarget(container, 'DIV')
    expect(screen.getByTestId('theme-frame')).toContainElement(target)
    expect(target.className).not.toContain('contents')
  })

  it('preserves fullBleed flex layout rules on the ThemeFrameSlot target', () => {
    env.themeLayout = 'theme'
    env.host = { status: 'active', reason: null, frame: ThemeChromeFrame, slots: null, reportRenderFailure: vi.fn() }
    const { container } = renderMainLayout({ fullBleed: true })
    const { target } = expectSkipLinkAndSingleTarget(container, 'DIV')
    expect(target.className).toContain('flex-1')
    expect(target.className).toContain('min-h-0')
    expect(target.className).toContain('flex')
    expect(target.className).toContain('flex-col')
    expect(target.className).not.toContain('contents')
  })
})
