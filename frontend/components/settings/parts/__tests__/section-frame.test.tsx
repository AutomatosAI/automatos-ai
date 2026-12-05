/**
 * PRD-293 §4.5 — the frame every Settings section is drawn in: the leave question names the section and is
 * asked only when something is unsaved and the move leaves the section; the Save bar is drawn only for a person
 * who may edit a section that has something to save; while the first read is out the loading shape is drawn,
 * and when it failed the failed card with Retry, and neither the form nor the Save bar; with no side content
 * the section is one column.
 */
import { useState } from 'react'
import type { MouseEvent } from 'react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const nav = vi.hoisted(() => ({ push: vi.fn(), pathname: '/settings/icons' }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push, replace: vi.fn() }),
  usePathname: () => nav.pathname,
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID, SectionFrame, sameSettingsSection } from '../section-frame'
import type { SectionFrameProps } from '../section-frame'
import { SECTION_LOADING, SECTION_READY } from '../section-read'

const AREAS: readonly DraftArea[] = [{ id: 'sidebar', label: 'Sidebar' }]
const reached = vi.fn()

function Card({ startDirty }: { readonly startDirty: boolean }) {
  const [dirty, setDirty] = useState(startDirty)
  useDraftPart({ id: 'icons', area: 'sidebar', label: 'Icon list', dirty, save: async () => setDirty(false), discard: () => setDirty(false) })
  return <span data-testid="the-form">{String(dirty)}</span>
}

function Links() {
  const stop = (event: MouseEvent) => { event.preventDefault(); reached() }
  return (
    <span>
      <a href="/settings/about" onClick={stop}>About</a>
      <a href="/settings/icons?group=sidebar" onClick={stop}>A query</a>
      <a href="/settings/icons#sidebar" onClick={stop}>A hash</a>
      <a href="/settings/icons/sidebar" onClick={stop}>In place</a>
    </span>
  )
}

function renderFrame(frame: Partial<SectionFrameProps> & { readonly startDirty?: boolean } = {}) {
  const { startDirty = true, ...rest } = frame
  return render(
    <SectionFrame
      section="icons" areas={AREAS} readOnly={false} read={SECTION_READY}
      main={<><Card startDirty={startDirty} /><Links /></>}
      {...rest}
    />,
  )
}

beforeEach(() => {
  nav.push.mockClear()
  reached.mockClear()
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the leave question', () => {
  it('is asked, naming the section and the card, when an unsaved part leaves for another section', () => {
    renderFrame()
    fireEvent.click(screen.getByText('About'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
    expect(screen.getByText('Icons has unsaved changes on Sidebar. Save them before you leave?')).toBeInTheDocument()
    expect(reached).not.toHaveBeenCalled()
  })

  it('is not asked when nothing is unsaved', () => {
    renderFrame({ startDirty: false })
    fireEvent.click(screen.getByText('About'))
    expect(screen.queryByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeNull()
    expect(reached).toHaveBeenCalledOnce()
  })

  it.each(['A query', 'A hash', 'In place'])('is not asked for a move within the section: %s', (link) => {
    renderFrame()
    fireEvent.click(screen.getByText(link))
    expect(screen.queryByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeNull()
    expect(reached).toHaveBeenCalledOnce()
  })
})

describe('the Save bar', () => {
  it('is drawn for a person who may edit, once something is unsaved', () => {
    renderFrame()
    expect(screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)).toHaveTextContent('Unsaved changes')
  })

  it('is not drawn for a person who may only read', () => {
    renderFrame({ readOnly: true })
    expect(screen.getByTestId('the-form')).toBeInTheDocument()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
  })

  it('is not drawn when the section has nothing to save', () => {
    renderFrame({ areas: [] })
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
  })
})

describe('the first read', () => {
  it('draws the loading shape and its words while it is out, and not the form', () => {
    renderFrame({ read: SECTION_LOADING })
    expect(screen.getByTestId('page-loading')).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Loading Icons…')
    expect(screen.queryByTestId('the-form')).toBeNull()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
  })

  it('draws the failed card when it failed: Retry reads again, and there is no form and no Save bar', () => {
    const retry = vi.fn()
    renderFrame({ read: { state: 'failed', retry, detail: 'The icons in use stay as they are.' } })
    expect(screen.getByRole('alert')).toHaveTextContent('Icons did not load')
    expect(screen.getByText('Nothing was changed. The icons in use stay as they are.')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(retry).toHaveBeenCalledOnce()
    expect(screen.queryByTestId('the-form')).toBeNull()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
  })
})

describe('the columns', () => {
  it('are one column when the section has no side content', () => {
    renderFrame()
    expect(screen.getByTestId('tab-main')).toContainElement(screen.getByTestId('the-form'))
    expect(screen.queryByTestId('tab-side')).toBeNull()
  })

  it('draw the side column beside the main when there is side content', () => {
    renderFrame({ side: <p>A fact</p> })
    expect(screen.getByTestId('tab-side')).toHaveTextContent('A fact')
    expect(screen.getByTestId('section-columns').style.gap).toBe('32px')
    expect(screen.getByTestId('tab-main').style.gap).toBe('16px')
    expect(screen.getByTestId('tab-side').style.gap).toBe('16px')
    expect(screen.getByTestId('tab-side').style.flexBasis).toBe('296px')
  })
})

describe('the same-section rule', () => {
  const same = sameSettingsSection('icons')

  it('takes the section address and any address under it', () => {
    expect(same('/settings/icons', '/settings/icons')).toBe(true)
    expect(same('/settings/icons', '/settings/icons/sidebar')).toBe(true)
  })

  it('refuses another section, a section whose name starts the same, and Settings itself', () => {
    expect(same('/settings/icons', '/settings/about')).toBe(false)
    expect(same('/settings/icons', '/settings/iconsx')).toBe(false)
    expect(same('/settings/icons', '/settings')).toBe(false)
  })

  it("refuses every move from /settings, the section's own address included: it is another route, drawn afresh", () => {
    expect(same('/settings', '/settings/icons')).toBe(false)
    expect(same('/settings', '/settings/icons/sidebar')).toBe(false)
  })
})
