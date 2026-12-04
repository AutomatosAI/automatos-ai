/**
 * PRD-292 §4.4, US-106 — core's menus draw a count beside Command Centre's Summary (Needs you),
 * Questions (open questions) and Watchlist (live watches): Studio's sidebar, its rail's small menu,
 * the classic rail (expanded and folded) and the classic phone menu.
 *
 * - The count is a small pill after the label, in each menu's look; the link's name carries it in
 *   words ("Summary, 16 waiting"). Board and the others carry none; zero, loading or failed: none.
 * - Cost: the three reads run only while Command Centre's sub-entries are on screen (its group open,
 *   or its small menu open), never on another page with the group closed. The open questions are
 *   asked for on behalf of every workspace role (PRD-292), never for someone with no role (or a
 *   role not yet known).
 */
import React from 'react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'

vi.setConfig({ testTimeout: 30_000 })

const nav = vi.hoisted(() => ({ pathname: '/chat' }))
vi.mock('next/navigation', () => ({ usePathname: () => nav.pathname }))
const icons = vi.hoisted(() => ({ data: {} as Record<string, string> }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => icons }))
vi.mock('@/components/shared', () => ({
  PremiumIcon: ({ name }: { name: string }) => <span data-testid="premium-icon" data-name={name} />,
}))
vi.mock('@/contexts/role-context', () => ({ useSystemRole: () => ({ systemRole: 'super_admin', isAdmin: true }) }))
const workspace = vi.hoisted(() => ({ role: 'owner' as string | null }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => (workspace.role === null ? null : { workspace: { role: workspace.role } }),
}))
const reads = vi.hoisted(() => ({ useNeedsYou: vi.fn(), useWatches: vi.fn(), useQuestions: vi.fn() }))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: reads.useNeedsYou }))
vi.mock('@/hooks/use-watches-api', () => ({ useWatches: reads.useWatches }))
vi.mock('@/hooks/use-approval-grants', () => ({ useQuestions: reads.useQuestions }))

import { MobileSidebar } from '../mobile-sidebar'
import { Sidebar } from '../sidebar'
import { StudioSidebar } from '../studio-sidebar'
import { pressWithPointer, stubLayoutObserver } from '../nav-sub-entries/__tests__/rail-menu-driver'
import { resetMenu, showMenu } from '@/lib/menu/store'
import { CORE_MENU } from '@/lib/menu/__tests__/menu-fixture'

const COUNT_SELECTOR = '[data-sub-entry-count]'

function renderStudio(pathname: string, collapsed = false) {
  nav.pathname = pathname
  showMenu(CORE_MENU)
  return render(<StudioSidebar collapsed={collapsed} />)
}

function renderRail(pathname: string, collapsed: boolean) {
  nav.pathname = pathname
  showMenu(CORE_MENU)
  return render(<Sidebar collapsed={collapsed} onToggle={() => {}} />)
}

function renderPhone(pathname: string) {
  nav.pathname = pathname
  showMenu(CORE_MENU)
  return render(<MobileSidebar onNavigate={() => {}} />)
}

function nothingRead() {
  expect(reads.useNeedsYou).not.toHaveBeenCalled()
  expect(reads.useWatches).not.toHaveBeenCalled()
  expect(reads.useQuestions).not.toHaveBeenCalled()
}

beforeAll(stubLayoutObserver)

beforeEach(() => {
  workspace.role = 'owner'
  reads.useNeedsYou.mockReturnValue({ data: { total: 16 }, isError: false })
  reads.useWatches.mockReturnValue({ data: { total: 2, watches: [] }, isError: false })
  reads.useQuestions.mockReturnValue({ data: { grants: [{ id: 1 }, { id: 2 }, { id: 3 }] }, isError: false })
})

afterEach(() => {
  cleanup()
  resetMenu()
  vi.clearAllMocks()
  nav.pathname = '/chat'
})

describe("Studio's sidebar: counts beside Command Centre's sub-entries", () => {
  it("draws Summary's, Questions' and Watchlist's counts on a Command Centre page, as a pill and in words", () => {
    const { container } = renderStudio('/command-center')
    const summary = screen.getByRole('link', { name: 'Summary, 16 waiting' })
    expect(summary).toHaveAttribute('href', '/command-center')
    expect(summary).toHaveAttribute('aria-current', 'page')
    const pill = within(summary).getByText('16')
    expect(pill).toHaveAttribute('aria-hidden', 'true')
    expect(pill).toHaveClass('rounded-full', 'font-mono', 'text-muted-foreground')
    expect(screen.getByRole('link', { name: 'Questions, 3 open' })).toHaveAttribute('href', '/command-center/questions')
    expect(screen.getByRole('link', { name: 'Watchlist, 2 live' })).toHaveAttribute('href', '/command-center/watchlist')
    expect(screen.getByRole('link', { name: 'Board' }).querySelector(COUNT_SELECTOR)).toBeNull()
    expect(container.querySelectorAll(COUNT_SELECTOR)).toHaveLength(3)
  })

  it('reads nothing while its group is closed on another page, and reads once it is opened', () => {
    const { container } = renderStudio('/chat')
    nothingRead()
    expect(container.querySelectorAll(COUNT_SELECTOR)).toHaveLength(0)
    fireEvent.click(screen.getByRole('button', { name: 'Show Command Centre pages' }))
    expect(reads.useNeedsYou).toHaveBeenCalled()
    expect(screen.getByRole('link', { name: 'Summary, 16 waiting' })).toBeInTheDocument()
  })

  it("reads nothing on another entry's page, with that entry's group open", () => {
    renderStudio('/agents/org-chart')
    expect(screen.getByRole('button', { name: 'Hide Agent Management pages' })).toHaveAttribute('aria-expanded', 'true')
    nothingRead()
  })

  it.each([['viewer'], ['member']])('asks for the questions for a workspace %s too (PRD-292: every role reads them)', (role) => {
    workspace.role = role
    renderStudio('/command-center/board')
    expect(reads.useQuestions).toHaveBeenCalled()
    expect(screen.getByRole('link', { name: 'Questions, 3 open' })).toBeInTheDocument()
  })

  it.each([[null], ['']])('never asks for the questions without a workspace role (%s); the other two still count', (role) => {
    workspace.role = role
    renderStudio('/command-center/board')
    expect(reads.useQuestions).not.toHaveBeenCalled()
    expect(reads.useNeedsYou).toHaveBeenCalled()
    expect(screen.getByRole('link', { name: 'Questions' }).querySelector(COUNT_SELECTOR)).toBeNull()
    expect(screen.getByRole('link', { name: 'Summary, 16 waiting' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Board' })).toHaveAttribute('aria-current', 'page')
  })

  it('draws nothing for a zero, a read still loading, or a read that failed', () => {
    reads.useNeedsYou.mockReturnValue({ data: { total: 0 }, isError: false })
    reads.useWatches.mockReturnValue({ data: undefined, isError: false })
    reads.useQuestions.mockReturnValue({ data: { grants: [{ id: 1 }] }, isError: true })
    const { container } = renderStudio('/command-center')
    expect(container.querySelectorAll(COUNT_SELECTOR)).toHaveLength(0)
    expect(screen.getByRole('link', { name: 'Summary' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Watchlist' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Questions' })).toBeInTheDocument()
  })

  it("collapsed: reads only once Command Centre's small menu is open, and draws the counts in it", async () => {
    renderStudio('/chat', true)
    nothingRead()
    pressWithPointer(screen.getByRole('button', { name: 'Command Centre' }))
    const menu = await screen.findByRole('menu')
    expect(within(menu).getByRole('menuitem', { name: 'Summary, 16 waiting' })).toHaveAttribute('href', '/command-center')
    expect(within(menu).getByRole('menuitem', { name: 'Watchlist, 2 live' })).toBeInTheDocument()
    expect(within(menu).getByRole('menuitem', { name: 'Questions, 3 open' })).toBeInTheDocument()
    expect(within(menu).getByRole('menuitem', { name: 'Board' })).toBeInTheDocument()
  })
})

describe('the classic rail and phone menu: the same counts, in their own look', () => {
  it('expanded rail: draws the counts in the classic pill', () => {
    renderRail('/command-center/questions', false)
    const questions = screen.getByRole('link', { name: 'Questions, 3 open' })
    expect(questions).toHaveAttribute('aria-current', 'page')
    expect(within(questions).getByText('3')).toHaveClass('rounded-full', 'bg-secondary/60')
  })

  it('folded rail: reads nothing until the small menu opens, then draws the counts in it', async () => {
    renderRail('/command-center', true)
    nothingRead()
    fireEvent.keyDown(screen.getByRole('button', { name: 'Command Centre, current section' }), { key: 'Enter' })
    const menu = await screen.findByRole('menu')
    const summary = within(menu).getByRole('menuitem', { name: 'Summary, 16 waiting' })
    expect(summary).toHaveAttribute('aria-current', 'page')
    expect(within(summary).getByText('16')).toHaveClass('rounded-full', 'bg-secondary')
  })

  it('phone menu: draws the counts in its own pill', () => {
    renderPhone('/command-center/watchlist')
    const watchlist = screen.getByRole('link', { name: 'Watchlist, 2 live' })
    expect(watchlist).toHaveAttribute('aria-current', 'page')
    expect(within(watchlist).getByText('2')).toHaveClass('rounded-full', 'py-0.5')
  })
})
