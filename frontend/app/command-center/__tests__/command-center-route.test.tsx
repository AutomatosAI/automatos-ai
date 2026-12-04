/**
 * PRD-246 US-007 — the route forks on the STYLE axis alone: the Studio style
 * renders the Studio surface at every width (it has a compact form now), the
 * Classic style renders the classic one. Width informs layout inside a
 * component, never which component.
 *
 * PRD-292 §4.1 (US-101, US-102) — `/command-center/<section>` draws the same
 * page (app/command-center/[...section]/page.tsx). Before anything is drawn, an
 * old `?tab=` link is replaced in place with its section's address, an old link
 * to one Playbook run with the run viewer, and an unknown section with
 * `/command-center`, in both styles.
 */
import { describe, it, expect, vi, afterEach } from 'vitest'
import { render, screen, cleanup } from '@testing-library/react'

const state = vi.hoisted(() => ({ tabletOrBelow: false, studio: true }))
const nav = vi.hoisted(() => ({ pathname: '/command-center', search: '', replace: vi.fn() }))
vi.mock('@/hooks/use-mobile', () => ({
  useIsMobile: () => false,
  useIsTabletOrBelow: () => state.tabletOrBelow,
}))
vi.mock('next/navigation', () => ({
  usePathname: () => nav.pathname,
  useSearchParams: () => new URLSearchParams(nav.search),
  useRouter: () => ({ replace: nav.replace, push: vi.fn() }),
}))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => state.studio }))
vi.mock('@/hooks/use-page-api', () => ({ usePageAPI: () => {} }))
vi.mock('@/components/layout/main-layout', () => ({
  MainLayout: ({ children }: { children: React.ReactNode }) => <div data-testid="layout">{children}</div>,
}))
vi.mock('@/components/command-center/command-center-shell', () => ({
  CommandCenterShell: () => <div data-testid="shell" />,
}))
vi.mock('@/components/activity/activity-page', () => ({
  ActivityPage: () => <div data-testid="classic" />,
}))

import CommandCenterPage from '@/app/command-center/page'
import CommandCenterSectionPage from '@/app/command-center/[...section]/page'

afterEach(() => {
  cleanup()
  state.tabletOrBelow = false
  state.studio = true
  nav.pathname = '/command-center'
  nav.search = ''
  nav.replace.mockClear()
})

describe('Command Centre route', () => {
  it('Studio style on desktop renders the shell', () => {
    render(<CommandCenterPage />)
    expect(screen.getByTestId('shell')).toBeInTheDocument()
    expect(screen.queryByTestId('classic')).toBeNull()
  })

  it('Classic style on desktop renders the classic page, never the shell', () => {
    state.studio = false
    render(<CommandCenterPage />)
    expect(screen.getByTestId('classic')).toBeInTheDocument()
    expect(screen.queryByTestId('shell')).toBeNull()
  })

  it('the Studio style renders the Studio surface at phone width too (PRD-246 US-007)', () => {
    state.tabletOrBelow = true
    render(<CommandCenterPage />)
    expect(screen.getByTestId('shell')).toBeInTheDocument()
    expect(screen.queryByTestId('classic')).toBeNull()
  })
})

describe('PRD-292 §4.1 — the sections have addresses', () => {
  it.each([
    ['Studio', true, 'shell'],
    ['Classic', false, 'classic'],
  ])('a section address draws the same page, in place (%s)', (_style, studio, testId) => {
    state.studio = studio
    nav.pathname = '/command-center/board'
    nav.search = 'task_id=42'
    render(<CommandCenterSectionPage />)
    expect(screen.getByTestId(testId)).toBeInTheDocument()
    expect(nav.replace).not.toHaveBeenCalled()
  })

  it.each([
    ['Studio', true],
    ['Classic', false],
  ])('an old ?tab= link is replaced with its section, its other parameters kept, and nothing drawn first (%s)', (_style, studio) => {
    state.studio = studio
    nav.search = 'tab=board&task_id=422&agent_id=9'
    const { container } = render(<CommandCenterPage />)
    expect(nav.replace).toHaveBeenCalledWith('/command-center/board?task_id=422')
    expect(container).toBeEmptyDOMElement()
  })

  it.each([
    ['tab=feed', '/command-center/activity'],
    ['tab=history&report=12', '/command-center/activity?report=12'],
    ['tab=summary&suggestion=s-1', '/command-center?suggestion=s-1'],
    ['tab=nowhere', '/command-center'],
  ])('?%s goes to %s', (search, href) => {
    nav.search = search
    render(<CommandCenterPage />)
    expect(nav.replace).toHaveBeenCalledWith(href)
  })

  it('an old link to one Playbook run opens it in the run viewer', () => {
    nav.search = 'openExecution=e1&recipeId=p1'
    render(<CommandCenterPage />)
    expect(nav.replace).toHaveBeenCalledWith('/activity/execution?id=e1&recipeId=p1')
  })

  it('an unknown section is replaced with /command-center, never the 404', () => {
    nav.pathname = '/command-center/nowhere'
    const { container } = render(<CommandCenterSectionPage />)
    expect(nav.replace).toHaveBeenCalledWith('/command-center')
    expect(container).toBeEmptyDOMElement()
  })

  it('leaves /command-center with no old parameter alone', () => {
    render(<CommandCenterPage />)
    expect(nav.replace).not.toHaveBeenCalled()
  })
})
