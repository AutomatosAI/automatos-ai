/**
 * PRD-291 US-406 — two of the three defects seen on the built page (the third, the tools badge, is proved in
 * tools-picker/__tests__/agent-tools-picker-tiles.test.tsx).
 *
 * - "Search agents": the magnifier is lifted above the search box (z-10), which otherwise painted over it, and
 *   lets clicks through to the box.
 * - The tab row: the ring is drawn for keyboard focus only (`focus-visible:`, never `focus:`), the browser's own
 *   outline is removed, a tab opened with a pointer gives up focus after the click (the press is not cancelled),
 *   nothing in the row calls focus when the open tab changes, and every tab can still be reached with the keyboard.
 */
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('next/link', async () => {
  const { forwardRef } = await import('react')
  return {
    default: forwardRef<HTMLAnchorElement, { href: string; children: ReactNode }>(function Link({ href, children, ...rest }, ref) {
      return <a ref={ref} href={href} {...rest}>{children}</a>
    }),
  }
})
vi.mock('@/components/shared', () => ({ PremiumIcon: () => <span data-testid="icon" /> }))

import { AGENT_PAGE_TABS } from '@/lib/agents/agent-address'
import { AgentListBody } from '../agent-list'
import { SEARCH_PLACEHOLDER } from '../agent-page-copy'
import { AgentTabRow } from '../agent-tab-row'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

function classesOf(element: Element): readonly string[] {
  return (element.getAttribute('class') ?? '').split(/\s+/).filter(Boolean)
}

describe('the magnifier in "Search agents"', () => {
  it('is drawn above the box, beside the input in the same positioned label, and lets clicks through', () => {
    render(<AgentListBody data={{ agents: [], loading: false, failed: false, cannotRunRead: null }} openAgentId={null} pinnedIds={[]} />)
    const input = screen.getByTestId('agent-list-search')
    const icon = screen.getByTestId('agent-list-search-icon')
    expect(icon).toHaveClass('absolute', 'z-10', 'pointer-events-none')
    expect(icon).toHaveAttribute('aria-hidden', 'true')
    expect(icon.parentElement).toBe(input.parentElement)
    expect(input.parentElement).toHaveClass('relative')
    expect(input).toHaveClass('pl-8')
    expect(screen.getByLabelText(SEARCH_PLACEHOLDER)).toBe(input)
  })
})

function renderRow(tab: (typeof AGENT_PAGE_TABS)[number] = 'general') {
  return render(<AgentTabRow agentId={12} tab={tab} dirtyTabs={[]} />)
}

function tabLinks(): HTMLAnchorElement[] {
  return within(screen.getByTestId('agent-tab-row')).getAllByRole('link') as HTMLAnchorElement[]
}

describe('the tab row: a focus ring for the keyboard only', () => {
  it('removes the browser outline and draws its ring on focus-visible only, never on focus', () => {
    renderRow('tools')
    for (const link of tabLinks()) {
      expect(link).toHaveClass('outline-none', 'focus-visible:ring-2', 'focus-visible:ring-inset', 'focus-visible:ring-ring')
      expect(classesOf(link).filter((c) => c.startsWith('focus:'))).toEqual([])
    }
  })

  it('a tab opened with a pointer gives up focus; the press is left alone and a keyboard click keeps focus', () => {
    renderRow('tools')
    const model = tabLinks().find((link) => link.getAttribute('data-tab') === 'model')
    if (!model) throw new Error('no Model tab')
    model.addEventListener('click', (event) => event.preventDefault()) // jsdom does not navigate

    expect(fireEvent.mouseDown(model, { button: 0 })).toBe(true) // not cancelled: the field in use loses focus as usual
    model.focus()
    fireEvent.click(model, { detail: 1 })
    expect(document.activeElement).not.toBe(model)

    model.focus()
    fireEvent.click(model, { detail: 0 }) // Enter on a focused link
    expect(document.activeElement).toBe(model)
  })

  it.each([
    ['mouse', 1, false],
    ['pen', 1, false],
    ['touch', 1, true],
    ['', 0, true],
  ] as const)('a click of pointerType %j (detail %d) keeps focus on the tab: %s', (pointerType, detail, keeps) => {
    renderRow('tools')
    const model = tabLinks().find((link) => link.getAttribute('data-tab') === 'model')
    if (!model) throw new Error('no Model tab')
    model.addEventListener('click', (event) => event.preventDefault()) // jsdom does not navigate
    // jsdom may have no PointerEvent: a MouseEvent with the pointer's type defined on it, as a browser's click has.
    const click = new MouseEvent('click', { bubbles: true, cancelable: true, detail })
    Object.defineProperty(click, 'pointerType', { value: pointerType })
    model.focus()
    fireEvent(model, click)
    expect(document.activeElement === model).toBe(keeps)
  })

  it('a click with no pointerType and a detail above 0 drops focus (a browser without PointerEvent clicks)', () => {
    renderRow('tools')
    const model = tabLinks().find((link) => link.getAttribute('data-tab') === 'model')
    if (!model) throw new Error('no Model tab')
    model.addEventListener('click', (event) => event.preventDefault())
    model.focus()
    fireEvent(model, new MouseEvent('click', { bubbles: true, cancelable: true, detail: 1 }))
    expect(document.activeElement).not.toBe(model)
  })

  it('nothing in the row calls focus when the open tab changes', () => {
    const focus = vi.spyOn(HTMLElement.prototype, 'focus')
    const { rerender } = renderRow('tools')
    rerender(<AgentTabRow agentId={12} tab="model" dirtyTabs={[]} />)
    rerender(<AgentTabRow agentId={12} tab="activity" dirtyTabs={[]} />)
    expect(focus).not.toHaveBeenCalled()
    expect(tabLinks().find((link) => link.getAttribute('aria-current') === 'page')?.getAttribute('data-tab')).toBe('activity')
  })

  it('keeps every tab reachable with the keyboard: links in the tab order, each able to take focus', () => {
    renderRow('tools')
    const links = tabLinks()
    expect(links.map((link) => link.getAttribute('data-tab'))).toEqual([...AGENT_PAGE_TABS])
    for (const link of links) {
      expect(link).toHaveAttribute('href')
      expect(link).not.toHaveAttribute('tabindex')
      link.focus()
      expect(document.activeElement).toBe(link)
    }
  })
})
