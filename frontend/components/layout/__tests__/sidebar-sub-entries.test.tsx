/**
 * PRD-291 §4.10, US-203 — the classic rail draws Agent Management's and Knowledge Base's
 * sub-entries.
 *
 * Expanded (256 wide): the same list as Studio's, indented under its entry. A link that goes
 * somewhere still folds the rail, as every entry did; opening or closing a group does not. Folded
 * to icons (64 wide, the default): the pages drop their own tab rows wherever this chrome is drawn,
 * so such an icon opens the same small menu of sub-entries beside the rail as Studio's rail does.
 */
import React from 'react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

vi.setConfig({ testTimeout: 30_000 })

const nav = vi.hoisted(() => ({ pathname: '/chat' }))
vi.mock('next/navigation', () => ({ usePathname: () => nav.pathname }))
// One stable object: a fresh one per render would be a new dependency on every render.
const icons = vi.hoisted(() => ({ data: {} as Record<string, string> }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => icons }))
vi.mock('@/components/shared', () => ({
  PremiumIcon: ({ name }: { name: string }) => <span data-testid="premium-icon" data-name={name} />,
}))

import { FOLDED_LABEL_SELECTOR, Sidebar } from '../sidebar'
import { SUB_ENTRIES_MARK_SELECTOR } from '../nav-sub-entries/rail-sub-menu'
import { pressWithPointer, settle, stubLayoutObserver } from '../nav-sub-entries/__tests__/rail-menu-driver'
import { resetMenu, showMenu } from '@/lib/menu/store'
import { AGENTS_CHILDREN, CORE_MENU, KB_CHILDREN } from '@/lib/menu/__tests__/menu-fixture'

function renderRail(pathname: string, collapsed: boolean, onToggle: (collapsed: boolean) => void = () => {}) {
  nav.pathname = pathname
  showMenu(CORE_MENU)
  return render(<Sidebar collapsed={collapsed} onToggle={onToggle} />)
}

function listOf(chevron: HTMLElement): HTMLElement {
  return document.getElementById(chevron.getAttribute('aria-controls') ?? '') as HTMLElement
}

function hrefs(list: HTMLElement): string[] {
  return Array.from(list.querySelectorAll('a')).map((a) => a.getAttribute('href') ?? '')
}

/** An entry's own link: the first link to `href` (its sub-entries come after it). */
function nameLink(container: HTMLElement, href: string): HTMLElement {
  return container.querySelector(`nav a[href="${href}"]`) as HTMLElement
}

beforeAll(stubLayoutObserver)

afterEach(() => {
  cleanup()
  resetMenu()
  nav.pathname = '/chat'
})

describe('the classic rail, expanded: sub-entries indented under their entry', () => {
  it('draws them with their addresses, opens the group by itself on /agents/org-chart and marks Org Chart, not its parent', () => {
    const { container } = renderRail('/agents/org-chart', false)
    const chevron = screen.getByRole('button', { name: 'Hide Agent Management pages' })
    expect(chevron).toHaveAttribute('aria-expanded', 'true')
    expect(hrefs(listOf(chevron))).toEqual(AGENTS_CHILDREN.map((child) => child.href))
    const current = container.querySelectorAll('[aria-current="page"]')
    expect(current).toHaveLength(1)
    expect(current[0]).toHaveAttribute('href', '/agents/org-chart')
    expect(current[0]).toHaveClass('bg-primary/10')
    const parent = nameLink(container, '/agents')
    expect(parent).not.toHaveClass('bg-primary/10')
    expect(parent).toHaveTextContent('current section')
    expect(container.querySelectorAll('nav a.bg-primary\\/10')).toHaveLength(1)
  })

  it("marks Roster on an agent's page", () => {
    const { container } = renderRail('/agents/12', false)
    const current = container.querySelectorAll('[aria-current="page"]')
    expect(current).toHaveLength(1)
    expect(current[0]).toHaveTextContent('Roster')
  })

  it('opens and closes a group with the chevron without folding the rail or going anywhere', () => {
    const onToggle = vi.fn()
    renderRail('/chat', false, onToggle)
    const kb = screen.getByRole('button', { name: 'Show Knowledge Base pages' })
    expect(listOf(kb)).toHaveAttribute('hidden')
    expect(hrefs(listOf(kb))).toEqual(KB_CHILDREN.map((child) => child.href))
    fireEvent.click(kb)
    expect(kb).toHaveAttribute('aria-expanded', 'true')
    expect(listOf(kb)).not.toHaveAttribute('hidden')
    fireEvent.click(kb)
    expect(kb).toHaveAttribute('aria-expanded', 'false')
    expect(onToggle).not.toHaveBeenCalled()
    expect(kb.closest('a')).toBeNull()
  })

  it('sends the name to the first sub-entry, opening the group, and folds the rail as any link does', () => {
    const onToggle = vi.fn()
    const { container } = renderRail('/chat', false, onToggle)
    const name = nameLink(container, KB_CHILDREN[0].href)
    expect(name).toHaveTextContent('Knowledge Base')
    fireEvent.click(name)
    expect(onToggle).toHaveBeenCalledWith(true)
    expect(screen.getByRole('button', { name: 'Hide Knowledge Base pages' })).toHaveAttribute('aria-expanded', 'true')
  })

  it('closed on the Roster: stays closed on an agent, and opens by itself again after another entry', () => {
    const { rerender } = renderRail('/agents', false)
    fireEvent.click(screen.getByRole('button', { name: 'Hide Agent Management pages' }))
    const moveTo = (pathname: string) => {
      nav.pathname = pathname
      rerender(<Sidebar collapsed={false} onToggle={() => {}} />)
    }
    moveTo('/agents/12')
    expect(screen.getByRole('button', { name: 'Show Agent Management pages' })).toHaveAttribute('aria-expanded', 'false')
    moveTo('/documents')
    expect(screen.getByRole('button', { name: 'Hide Knowledge Base pages' })).toHaveAttribute('aria-expanded', 'true')
    moveTo('/agents')
    expect(screen.getByRole('button', { name: 'Hide Agent Management pages' })).toHaveAttribute('aria-expanded', 'true')
  })

  it('folds the rail when a sub-entry is followed', () => {
    const onToggle = vi.fn()
    renderRail('/agents', false, onToggle)
    const list = listOf(screen.getByRole('button', { name: 'Hide Agent Management pages' }))
    fireEvent.click(within(list).getByText('Org Chart'))
    expect(onToggle).toHaveBeenCalledWith(true)
  })
})

describe('the classic rail, folded to icons: the same small menu as Studio rail', () => {
  it('marks only the icons whose entry has sub-entries; the others stay links', () => {
    const { container } = renderRail('/chat', true)
    const marks = Array.from(container.querySelectorAll(SUB_ENTRIES_MARK_SELECTOR))
    // PRD-292 §4.3: Command Centre has its sections too.
    expect(marks.map((mark) => mark.closest('button')?.getAttribute('aria-label'))).toEqual(['Command Center', 'Agent Management', 'Knowledge Base'])
    expect(container.querySelector('nav a[href="/tools"]')).not.toBeNull()
    expect(container.querySelector(`nav a[href="/tools"] ${SUB_ENTRIES_MARK_SELECTOR}`)).toBeNull()
  })

  it('opens on a press and lists the sub-entries; choosing one closes it and does not unfold the rail', async () => {
    const onToggle = vi.fn()
    renderRail('/chat', true, onToggle)
    pressWithPointer(screen.getByRole('button', { name: 'Knowledge Base' }))
    const menu = await screen.findByRole('menu')
    expect(within(menu).getAllByRole('menuitem').map((item) => item.getAttribute('href'))).toEqual(KB_CHILDREN.map((child) => child.href))
    fireEvent.click(within(menu).getByRole('menuitem', { name: 'Database' }))
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
    expect(onToggle).not.toHaveBeenCalled()
  })

  it('opens on the Right arrow, marks the page inside it, and closes on Esc with focus back on the icon', async () => {
    renderRail('/documents/memory', true)
    const icon = screen.getByRole('button', { name: 'Knowledge Base, current section' })
    icon.focus()
    fireEvent.keyDown(icon, { key: 'ArrowRight' })
    const menu = await screen.findByRole('menu')
    expect(within(menu).getByRole('menuitem', { name: 'Memory' })).toHaveAttribute('aria-current', 'page')
    await settle()
    fireEvent.keyDown(document.activeElement ?? document.body, { key: 'Escape' })
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
    await waitFor(() => expect(icon).toHaveFocus())
  })

  it('opens on Enter', async () => {
    renderRail('/chat', true)
    fireEvent.keyDown(screen.getByRole('button', { name: 'Agent Management' }), { key: 'Enter' })
    expect(await screen.findByRole('menu')).toBeInTheDocument()
  })

  it('draws the hover label inside the icon button as phrasing content, and not while its menu is open', async () => {
    renderRail('/chat', true)
    const icon = screen.getByRole('button', { name: 'Agent Management' })
    expect(icon.querySelector('div')).toBeNull()
    const label = icon.querySelector(FOLDED_LABEL_SELECTOR)
    expect(label?.tagName).toBe('SPAN')
    expect(label).toHaveTextContent('Agent Management')
    icon.focus()
    fireEvent.keyDown(icon, { key: 'Enter' })
    await screen.findByRole('menu')
    expect(icon.querySelector(FOLDED_LABEL_SELECTOR)).toBeNull()
    await settle()
    fireEvent.keyDown(document.activeElement ?? document.body, { key: 'Escape' })
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
    expect(icon.querySelector(FOLDED_LABEL_SELECTOR)).toHaveTextContent('Agent Management')
  })
})

describe('the classic rail layout: flex column with scrollable nav and flow footer', () => {
  it('expanded: uses a flex column with a shrink-0 header, scrollable nav, and non-absolute pinned footer', () => {
    const { container } = renderRail('/chat', false)
    const root = container.firstElementChild as HTMLElement
    const header = root.firstElementChild as HTMLElement
    const navEl = container.querySelector('nav') as HTMLElement
    const docsLink = screen.getByRole('link', { name: /Docs/i })
    const settingsLink = screen.getByRole('link', { name: /Settings/i })
    const footer = docsLink.parentElement as HTMLElement

    expect(root).toHaveClass('flex', 'flex-col', 'h-screen')
    expect(header).toHaveClass('shrink-0')
    expect(navEl).toHaveClass('flex-1', 'min-h-0', 'overflow-y-auto')
    expect(navEl).not.toHaveClass('overflow-visible')
    expect(footer).toContainElement(settingsLink)
    expect(footer).toHaveClass('shrink-0', 'border-t')
    expect(footer).not.toHaveClass('absolute')
  })

  it('folded: keeps overflow-visible on nav so hover labels are not clipped, with a flow footer', () => {
    const { container } = renderRail('/chat', true)
    const root = container.firstElementChild as HTMLElement
    const navEl = container.querySelector('nav') as HTMLElement
    const docsLink = container.querySelector('a[href="https://docs.automatos.app"]') as HTMLElement
    const footer = docsLink.parentElement as HTMLElement

    expect(root).toHaveClass('flex', 'flex-col', 'h-screen')
    expect(navEl).toHaveClass('flex-1', 'min-h-0', 'overflow-visible')
    expect(navEl).not.toHaveClass('overflow-y-auto')
    expect(footer).toHaveClass('shrink-0', 'border-t')
    expect(footer).not.toHaveClass('absolute')
  })
})
