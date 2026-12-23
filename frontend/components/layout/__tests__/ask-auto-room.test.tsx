/**
 * PRD-315 4.16: every page that shows the floating Ask Auto button ends with room for it, and a page that does not
 * show it has none. MainLayout marks its shell while the button is there, and ask-auto-room.css gives the room to
 * the box that scrolls. vitest loads no stylesheet, so the rules are read as text and their selectors are tried on
 * the shells MainLayout draws.
 */
import React from 'react'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { cssRules } from '@/lib/__tests__/css-cascade'
import type { ThemeHostContextValue } from '@/components/theme-host/theme-host-context'

const at = vi.hoisted(() => ({ pathname: '/agents', phone: false, studio: true }))
vi.mock('next/navigation', () => ({ usePathname: () => at.pathname, useRouter: () => ({ push: vi.fn(), replace: vi.fn() }) }))
vi.mock('framer-motion', () => ({
  motion: { div: ({ children, className }: { children?: React.ReactNode; className?: string }) => <div className={className}>{children}</div> },
}))
vi.mock('../sidebar', () => ({ Sidebar: () => null }))
vi.mock('../mobile-sidebar', () => ({ MobileSidebar: () => null }))
vi.mock('../header', () => ({ Header: () => null }))
vi.mock('../studio-sidebar', () => ({ StudioSidebar: () => null }))
vi.mock('../studio-header', () => ({ StudioHeader: () => null }))
// Its open panel is beside the page, not in it: a bar of its own is not a page's bar.
vi.mock('../../chatbot/chat-widget', () => ({
  AutoWidget: ({ visible }: { visible?: boolean }) => (visible ? <div><p className="sticky bottom-0">Ask Auto</p></div> : null),
}))
vi.mock('@/hooks/use-mobile', () => ({ useIsTabletOrBelow: () => at.phone, useIsMobile: () => at.phone }))
vi.mock('@/hooks/use-studio-theme', () => ({
  useIsStudio: () => at.studio, useActiveTheme: () => null, useThemeLayout: () => 'fallback',
}))

import { ThemeHostContext } from '@/components/theme-host/theme-host-context'
import { MainLayout } from '../main-layout'

const FRONTEND = path.resolve(__dirname, '..', '..', '..')
const source = (file: string) => readFileSync(path.join(FRONTEND, file), 'utf8')

const MARK = '[data-ask-auto-room]'
/** The part of the padded page's rule that leaves out a page with a bar at its foot; tried on its own below. */
const NO_BAR = ':not(:has(.sticky.bottom-0))'
const RULES = cssRules(source('components/layout/ask-auto-room.css'))
const selectorsOf = (body: RegExp) => RULES.filter((rule) => body.test(rule.body)).flatMap((rule) => rule.selectors)
const ROOM_SELECTORS = selectorsOf(/padding-bottom:\s*var\(--ask-auto-room\)/).map((selector) => selector.replace(NO_BAR, ''))
const BAR_SELECTORS = selectorsOf(/padding-right:/)

const withRoom = () => ROOM_SELECTORS.flatMap((selector) => Array.from(document.querySelectorAll(selector)))

function show(props: { fullBleed?: boolean; page?: React.ReactNode } = {}) {
  return render(<MainLayout fullBleed={props.fullBleed}>{props.page ?? <p>The page</p>}</MainLayout>)
}

const REM_PX = 16
const px = (text: string, pattern: RegExp) => Number(pattern.exec(text)?.[1]) * REM_PX

beforeEach(() => {
  window.localStorage.clear()
  Object.assign(at, { pathname: '/agents', phone: false, studio: true })
})
afterEach(() => vi.clearAllMocks())

describe('a page that shows the Ask Auto button ends with room for it', () => {
  it.each([
    ['Studio on a desktop', { studio: true, phone: false }],
    ['Classic on a desktop', { studio: false, phone: false }],
    ['Studio on a phone', { studio: true, phone: true }],
    ['Classic on a phone', { studio: false, phone: true }],
  ])('%s: a padded page, in the box that holds it', (_where, screenIs) => {
    Object.assign(at, screenIs)
    const { container } = show()
    expect(withRoom()).toEqual([container.querySelector('main')])
  })

  it.each([
    ['desktop', false],
    ['phone', true],
  ])('Studio on a %s: a full-width page, in the frame that scrolls and nowhere else', (_where, phone) => {
    Object.assign(at, { studio: true, phone })
    const { container } = show({ fullBleed: true, page: <div className="cc-page"><p>The page</p></div> })
    expect(withRoom()).toEqual([container.querySelector('.cc-page')])
  })

  it('on a phone: a page that is one scrolling list, in the list', () => {
    at.phone = true
    const { container } = show({ fullBleed: true, page: <nav className="overflow-y-auto">The list</nav> })
    expect(withRoom()).toEqual([container.querySelector('nav')])
  })

  it('is as deep as the button and its distance from the corner', () => {
    const widget = source('components/chatbot/chat-widget.tsx')
    const button = px(widget, /className="w-(\d+) h-\1 rounded-full bg-primary\/90 /) / 4
    const corner = px(widget, /'bottom-right': 'bottom-\d+ right-\d+ md:bottom-(\d+) md:right-\d+'/) / 4
    const room = px(source('components/layout/ask-auto-room.css'), /--ask-auto-room:\s*([\d.]+)rem/)
    expect(button + corner).toBe(64)
    expect(room).toBeGreaterThanOrEqual(button + corner)
  })
})

describe('a page without the button', () => {
  it.each(['/chat', '/chat/older', '/rooms', '/rooms/one'])('%s has no mark and no room', (pathname) => {
    at.pathname = pathname
    show()
    expect(screen.queryByText('Ask Auto')).toBeNull()
    expect(document.querySelector(MARK)).toBeNull()
    expect(withRoom()).toEqual([])
  })

  it('is what every rule of the stylesheet leaves alone: each one starts at the mark', () => {
    expect(ROOM_SELECTORS.length).toBeGreaterThan(0)
    for (const selector of RULES.flatMap((rule) => rule.selectors)) expect(selector.startsWith(MARK)).toBe(true)
  })
})

describe('an installed theme', () => {
  it('draws its own shell, which is not marked and keeps its size', () => {
    const Frame = ({ children, autoWidget }: { children?: React.ReactNode; autoWidget?: React.ReactNode }) => (
      <section data-testid="theme-frame">{children}{autoWidget}</section>
    )
    const host: ThemeHostContextValue = { status: 'active', reason: null, frame: Frame, slots: null, reportRenderFailure: vi.fn() }
    render(<ThemeHostContext.Provider value={host}><MainLayout><p>The page</p></MainLayout></ThemeHostContext.Provider>)
    expect(screen.getByTestId('theme-frame')).toHaveTextContent('Ask Auto')
    expect(document.querySelector(MARK)).toBeNull()
    expect(withRoom()).toEqual([])
  })
})

describe('a page with room of its own for a theme', () => {
  it('keeps it in a theme, and adds none to the room the shell gives', () => {
    const OWN_ROOM = /pb-24[\s\S]*data-own-room=/
    for (const page of ['open/open-dashboard.tsx', 'alerts/workspace-alerts-panel.tsx']) {
      expect(source(`components/dashboards/${page}`)).toMatch(OWN_ROOM)
    }
    show({ page: <div data-testid="own" data-own-room="" /> })
    const cleared = selectorsOf(/padding-bottom:\s*0/).flatMap((selector) => Array.from(document.querySelectorAll(selector)))
    expect(cleared).toEqual([screen.getByTestId('own')])
  })
})

describe('a bar pinned to the foot of a page', () => {
  it('ends beside the button, and the page gets no room that would lift the bar', () => {
    show({ page: <div data-testid="bar" className="sticky bottom-0">Save</div> })
    for (const selector of BAR_SELECTORS) expect(Array.from(document.querySelectorAll(selector))).toEqual([screen.getByTestId('bar')])
    expect(BAR_SELECTORS.length).toBeGreaterThan(0)
    const padded = selectorsOf(/padding-bottom:\s*var\(--ask-auto-room\)/).filter((selector) => /main:not/.test(selector))
    expect(padded).toHaveLength(1)
    expect(padded[0].endsWith(NO_BAR)).toBe(true)
  })

  it('is one the rule knows: the Save bar and the dashboard bar are both pinned with these classes', () => {
    expect(source('components/shared/page/draft/save-bar.tsx')).toMatch(/'sticky bottom-0 /)
    expect(source('components/dashboards/draft/tell-auto-dock.tsx')).toMatch(/className="[^"]*\bsticky bottom-0 /)
  })
})
