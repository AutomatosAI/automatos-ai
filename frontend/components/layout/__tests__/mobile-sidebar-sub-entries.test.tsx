/**
 * PRD-291 §4.10, US-203 — the classic phone menu draws Agent Management's and Knowledge Base's
 * sub-entries indented under their entry, in 48-pixel rows, with the 44-pixel chevron the design's
 * phone menu draws. Following a link closes the sheet; the chevron leaves it open.
 */
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'

vi.setConfig({ testTimeout: 30_000 })

const nav = vi.hoisted(() => ({ pathname: '/chat' }))
vi.mock('next/navigation', () => ({ usePathname: () => nav.pathname }))
const icons = vi.hoisted(() => ({ data: {} as Record<string, string> }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => icons }))
vi.mock('@/components/shared', () => ({
  PremiumIcon: ({ name }: { name: string }) => <span data-testid="premium-icon" data-name={name} />,
}))
const roleRef = vi.hoisted(() => ({ current: { systemRole: 'super_admin', isAdmin: true } }))
vi.mock('@/contexts/role-context', () => ({ useSystemRole: () => roleRef.current }))

import { MobileSidebar } from '../mobile-sidebar'
import { resetMenu, showMenu } from '@/lib/menu/store'
import { AGENTS_CHILDREN, CORE_MENU, KB_CHILDREN } from '@/lib/menu/__tests__/menu-fixture'

function renderPhone(pathname: string, onNavigate: () => void = () => {}) {
  nav.pathname = pathname
  showMenu(CORE_MENU)
  return render(<MobileSidebar onNavigate={onNavigate} />)
}

function listOf(chevron: HTMLElement): HTMLElement {
  return document.getElementById(chevron.getAttribute('aria-controls') ?? '') as HTMLElement
}

afterEach(() => {
  cleanup()
  resetMenu()
  nav.pathname = '/chat'
})

describe('the classic phone menu: sub-entries indented under their entry', () => {
  it('opens the group by itself on /agents/org-chart and marks Org Chart in a 48-pixel row, not its parent', () => {
    const { container } = renderPhone('/agents/org-chart')
    const chevron = screen.getByRole('button', { name: 'Hide Agent Management pages' })
    expect(chevron).toHaveAttribute('aria-expanded', 'true')
    expect(chevron).toHaveClass('w-11', 'h-11')
    const list = listOf(chevron)
    expect(Array.from(list.querySelectorAll('a')).map((a) => a.getAttribute('href'))).toEqual(AGENTS_CHILDREN.map((child) => child.href))
    const current = container.querySelectorAll('[aria-current="page"]')
    expect(current).toHaveLength(1)
    expect(current[0]).toHaveAttribute('href', '/agents/org-chart')
    expect(current[0]).toHaveClass('bg-primary/10', 'min-h-[48px]')
    const parent = container.querySelector('nav a[href="/agents"]') as HTMLElement
    expect(parent).not.toHaveClass('bg-primary/10')
    expect(parent).toHaveTextContent('current section')
  })

  it("marks Roster on an agent's page", () => {
    const { container } = renderPhone('/agents/12')
    const current = container.querySelectorAll('[aria-current="page"]')
    expect(current).toHaveLength(1)
    expect(current[0]).toHaveTextContent('Roster')
  })

  it('opens and closes a group with the chevron and leaves the sheet open', () => {
    const onNavigate = vi.fn()
    renderPhone('/chat', onNavigate)
    const kb = screen.getByRole('button', { name: 'Show Knowledge Base pages' })
    expect(listOf(kb)).toHaveAttribute('hidden')
    fireEvent.click(kb)
    expect(kb).toHaveAttribute('aria-expanded', 'true')
    expect(listOf(kb)).not.toHaveAttribute('hidden')
    fireEvent.click(kb)
    expect(kb).toHaveAttribute('aria-expanded', 'false')
    expect(onNavigate).not.toHaveBeenCalled()
  })

  it('sends the name to the first sub-entry, opening the group and closing the sheet', () => {
    const onNavigate = vi.fn()
    const { container } = renderPhone('/chat', onNavigate)
    const name = container.querySelector(`nav a[href="${KB_CHILDREN[0].href}"]`) as HTMLElement
    expect(name).toHaveTextContent('Knowledge')
    fireEvent.click(name)
    expect(onNavigate).toHaveBeenCalledTimes(1)
    expect(screen.getByRole('button', { name: 'Hide Knowledge Base pages' })).toHaveAttribute('aria-expanded', 'true')
  })

  it('closed on the Roster: stays closed on an agent, and opens by itself again after another entry', () => {
    const { rerender } = renderPhone('/agents')
    fireEvent.click(screen.getByRole('button', { name: 'Hide Agent Management pages' }))
    const moveTo = (pathname: string) => {
      nav.pathname = pathname
      rerender(<MobileSidebar onNavigate={() => {}} />)
    }
    moveTo('/agents/12')
    expect(screen.getByRole('button', { name: 'Show Agent Management pages' })).toHaveAttribute('aria-expanded', 'false')
    moveTo('/documents')
    expect(screen.getByRole('button', { name: 'Hide Knowledge Base pages' })).toHaveAttribute('aria-expanded', 'true')
    moveTo('/agents')
    expect(screen.getByRole('button', { name: 'Hide Agent Management pages' })).toHaveAttribute('aria-expanded', 'true')
  })

  it('closes the sheet when a sub-entry is followed', () => {
    const onNavigate = vi.fn()
    renderPhone('/documents/database', onNavigate)
    const list = listOf(screen.getByRole('button', { name: 'Hide Knowledge Base pages' }))
    fireEvent.click(within(list).getByText('Memory'))
    expect(onNavigate).toHaveBeenCalledTimes(1)
  })
})
