/**
 * PRD-291 §4.10, US-202 — Studio's sidebar draws Agent Management's and Knowledge Base's
 * sub-entries, by mouse and by keyboard.
 *
 * Expanded: an entry with sub-entries has a chevron that only opens or closes it; its name goes to
 * its first sub-entry and opens it; it opens by itself on one of its pages and the person can still
 * close it; the sub-entry that is the page has `aria-current` and the fill, and its parent has
 * neither but says it holds the page. Collapsed (the rail): such an icon carries a corner mark and
 * opens a small menu of its sub-entries on a press, Enter or the Right arrow; Esc closes it and
 * focus goes back to the icon.
 */
import React from 'react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

vi.setConfig({ testTimeout: 30_000 })

const nav = vi.hoisted(() => ({ pathname: '/chat' }))
vi.mock('next/navigation', () => ({ usePathname: () => nav.pathname }))

import { StudioSidebar } from '../studio-sidebar'
import { SUB_ENTRIES_MARK_SELECTOR } from '../nav-sub-entries/rail-sub-menu'
import { pressWithPointer, settle, stubLayoutObserver } from '../nav-sub-entries/__tests__/rail-menu-driver'
import { resetMenu, showMenu } from '@/lib/menu/store'
import { AGENTS_CHILDREN, CORE_MENU, KB_CHILDREN } from '@/lib/menu/__tests__/menu-fixture'

function renderStudio(pathname: string, collapsed = false, alerts?: Record<string, string | number>) {
  nav.pathname = pathname
  showMenu(CORE_MENU)
  return render(<StudioSidebar collapsed={collapsed} alerts={alerts} />)
}

/** The list a chevron controls. */
function listOf(chevron: HTMLElement): HTMLElement {
  const id = chevron.getAttribute('aria-controls') ?? ''
  return document.getElementById(id) as HTMLElement
}

function hrefs(list: HTMLElement): string[] {
  return Array.from(list.querySelectorAll('a')).map((a) => a.getAttribute('href') ?? '')
}

/** An entry's own link (its name), which is an `.sh-item`; its sub-entries are `.sh-sub`. */
function nameLink(container: HTMLElement, href: string): HTMLElement {
  return container.querySelector(`nav a.sh-item[href="${href}"]`) as HTMLElement
}

beforeAll(stubLayoutObserver)

afterEach(() => {
  cleanup()
  resetMenu()
  nav.pathname = '/chat'
})

describe("Studio's sidebar, expanded: sub-entries under their entry", () => {
  it('draws each sub-entry as a link with its address, closed away from its pages, and no chevron on an entry without any', () => {
    renderStudio('/chat')
    const agents = screen.getByRole('button', { name: 'Show Agent Management pages' })
    expect(agents).toHaveAttribute('aria-expanded', 'false')
    expect(listOf(agents)).toHaveAttribute('hidden')
    expect(hrefs(listOf(agents))).toEqual(AGENTS_CHILDREN.map((child) => child.href))
    const kb = screen.getByRole('button', { name: 'Show Knowledge Base pages' })
    expect(hrefs(listOf(kb))).toEqual(KB_CHILDREN.map((child) => child.href))
    expect(screen.queryByRole('button', { name: /Tools/ })).toBeNull()
    expect(screen.queryByRole('button', { name: /Chat/ })).toBeNull()
  })

  it('opens by itself on /agents/org-chart: Org Chart is the page, its parent holds it with no fill', () => {
    const { container } = renderStudio('/agents/org-chart')
    const chevron = screen.getByRole('button', { name: 'Hide Agent Management pages' })
    expect(chevron).toHaveAttribute('aria-expanded', 'true')
    expect(listOf(chevron)).not.toHaveAttribute('hidden')
    const current = container.querySelectorAll('[aria-current="page"]')
    expect(current).toHaveLength(1)
    expect(current[0]).toHaveAttribute('href', '/agents/org-chart')
    expect(current[0]).toHaveClass('sh-sub', 'active')
    const parent = nameLink(container, '/agents')
    expect(parent).not.toHaveAttribute('aria-current')
    expect(parent).not.toHaveClass('active')
    expect(parent).toHaveClass('holds')
    expect(parent).toHaveTextContent('current section')
    expect(screen.getByRole('button', { name: 'Show Knowledge Base pages' })).toHaveAttribute('aria-expanded', 'false')
  })

  it("marks Roster on an agent's page", () => {
    const { container } = renderStudio('/agents/12')
    const current = container.querySelectorAll('[aria-current="page"]')
    expect(current).toHaveLength(1)
    expect(current[0]).toHaveAttribute('href', '/agents')
    expect(current[0]).toHaveClass('sh-sub')
    expect(screen.getByRole('button', { name: 'Hide Agent Management pages' })).toHaveAttribute('aria-expanded', 'true')
  })

  it('opens and closes with the chevron, which is a button and goes nowhere; opening one does not close another', () => {
    renderStudio('/chat')
    const agents = screen.getByRole('button', { name: 'Show Agent Management pages' })
    expect(agents).toHaveAttribute('type', 'button')
    expect(agents.closest('a')).toBeNull()
    fireEvent.click(agents)
    expect(agents).toHaveAttribute('aria-expanded', 'true')
    expect(agents).toHaveAccessibleName('Hide Agent Management pages')
    fireEvent.click(screen.getByRole('button', { name: 'Show Knowledge Base pages' }))
    expect(screen.getByRole('button', { name: 'Hide Knowledge Base pages' })).toHaveAttribute('aria-expanded', 'true')
    expect(agents).toHaveAttribute('aria-expanded', 'true')
    fireEvent.click(agents)
    expect(agents).toHaveAttribute('aria-expanded', 'false')
    expect(listOf(agents)).toHaveAttribute('hidden')
    expect(nav.pathname).toBe('/chat')
  })

  it('can be closed on one of its pages, and stays closed on a move to another of its pages', () => {
    const { rerender } = renderStudio('/agents/org-chart')
    fireEvent.click(screen.getByRole('button', { name: 'Hide Agent Management pages' }))
    expect(screen.getByRole('button', { name: 'Show Agent Management pages' })).toHaveAttribute('aria-expanded', 'false')
    nav.pathname = '/agents/skills'
    rerender(<StudioSidebar />)
    expect(screen.getByRole('button', { name: 'Show Agent Management pages' })).toHaveAttribute('aria-expanded', 'false')
  })

  it('closed on the Roster: stays closed on an agent, and opens by itself again after another entry', () => {
    const { rerender } = renderStudio('/agents')
    fireEvent.click(screen.getByRole('button', { name: 'Hide Agent Management pages' }))
    nav.pathname = '/agents/12'
    rerender(<StudioSidebar />)
    expect(screen.getByRole('button', { name: 'Show Agent Management pages' })).toHaveAttribute('aria-expanded', 'false')
    nav.pathname = '/documents'
    rerender(<StudioSidebar />)
    expect(screen.getByRole('button', { name: 'Hide Knowledge Base pages' })).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByRole('button', { name: 'Show Agent Management pages' })).toHaveAttribute('aria-expanded', 'false')
    nav.pathname = '/agents'
    rerender(<StudioSidebar />)
    expect(screen.getByRole('button', { name: 'Hide Agent Management pages' })).toHaveAttribute('aria-expanded', 'true')
  })

  it('sends the name to the first sub-entry and opens the group when it is pressed', () => {
    const { container } = renderStudio('/chat')
    const name = nameLink(container, KB_CHILDREN[0].href)
    expect(name).toHaveTextContent('Knowledge Base')
    fireEvent.click(name)
    expect(screen.getByRole('button', { name: 'Hide Knowledge Base pages' })).toHaveAttribute('aria-expanded', 'true')
  })

  it("keeps an entry's alert badge on its name", () => {
    const { container } = renderStudio('/chat', false, { agents: 2 })
    expect(within(nameLink(container, '/agents')).getByText('2')).toHaveClass('sh-ct')
  })
})

describe("Studio's rail (collapsed): a small menu of sub-entries beside the rail", () => {
  it('puts a corner mark only on the icons whose entry has sub-entries; the others stay plain links', () => {
    const { container } = renderStudio('/chat', true)
    const marks = Array.from(container.querySelectorAll(SUB_ENTRIES_MARK_SELECTOR))
    // PRD-292 §4.3: Command Centre has its sections too.
    expect(marks.map((mark) => mark.closest('button')?.getAttribute('aria-label'))).toEqual(['Command Centre', 'Agent Management', 'Knowledge Base'])
    const tools = container.querySelector('nav a[href="/tools"]') as HTMLElement
    expect(tools).toHaveAttribute('title', 'Tools & Integrations')
    expect(tools.querySelector(SUB_ENTRIES_MARK_SELECTOR)).toBeNull()
    expect(screen.getByRole('button', { name: 'Agent Management' })).toHaveAttribute('aria-haspopup', 'menu')
  })

  it('opens on a press, listing the sub-entries with their addresses', async () => {
    renderStudio('/chat', true)
    pressWithPointer(screen.getByRole('button', { name: 'Agent Management' }))
    const menu = await screen.findByRole('menu')
    const items = within(menu).getAllByRole('menuitem')
    expect(items.map((item) => item.getAttribute('href'))).toEqual(AGENTS_CHILDREN.map((child) => child.href))
  })

  it('opens on Enter', async () => {
    renderStudio('/chat', true)
    fireEvent.keyDown(screen.getByRole('button', { name: 'Knowledge Base' }), { key: 'Enter' })
    const menu = await screen.findByRole('menu')
    expect(within(menu).getAllByRole('menuitem').map((item) => item.textContent)).toEqual(KB_CHILDREN.map((child) => child.label))
  })

  it('opens on the Right arrow', async () => {
    renderStudio('/chat', true)
    fireEvent.keyDown(screen.getByRole('button', { name: 'Agent Management' }), { key: 'ArrowRight' })
    expect(await screen.findByRole('menu')).toBeInTheDocument()
  })

  it('closes on Esc and gives focus back to the icon', async () => {
    renderStudio('/chat', true)
    const icon = screen.getByRole('button', { name: 'Agent Management' })
    icon.focus()
    fireEvent.keyDown(icon, { key: 'Enter' })
    await screen.findByRole('menu')
    await settle()
    fireEvent.keyDown(document.activeElement ?? document.body, { key: 'Escape' })
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
    await waitFor(() => expect(icon).toHaveFocus())
  })

  it('marks the sub-entry that is the page inside the menu, and the icon holding it', async () => {
    renderStudio('/agents/org-chart', true)
    const icon = screen.getByRole('button', { name: 'Agent Management, current section' })
    expect(icon).toHaveClass('sh-item', 'active')
    fireEvent.keyDown(icon, { key: 'Enter' })
    const menu = await screen.findByRole('menu')
    expect(within(menu).getByRole('menuitem', { name: 'Org Chart' })).toHaveAttribute('aria-current', 'page')
    expect(within(menu).getByRole('menuitem', { name: 'Roster' })).not.toHaveAttribute('aria-current')
  })
})
