/**
 * PRD-293 §4.5 — one leave question for a page that holds two drafts, each with its own guard (a Settings
 * section's body and its Advanced card): one question names every unsaved area; Save saves every draft and leaves
 * only when all of them saved; Discard puts every one back; Stay keeps them all. A move one unsaved draft's rule
 * calls its own page asks only when another unsaved draft's rule says it leaves.
 */
import { useEffect, useState } from 'react'
import type { MouseEvent, ReactNode } from 'react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const nav = vi.hoisted(() => ({ push: vi.fn(), pathname: '/settings/limits' }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push, replace: vi.fn() }),
  usePathname: () => nav.pathname,
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { DraftProvider, useDraft, useDraftPart } from '../draft-registry'
import type { SamePageRule } from '../leave-decision'
import { LeaveGuard, useLeaveNavigate } from '../leave-guard'
import { LeaveScope, useLeaveScopeDirty } from '../leave-scope'

const sameLimits: SamePageRule = (_from, to) => to === '/settings/limits'
const everywhere: SamePageRule = (_from, to) => to.startsWith('/settings/')

const refuse = { body: false, advanced: false }
const reached = vi.fn()

function Part({ id, label, startDirty }: { id: 'body' | 'advanced'; label: string; startDirty: boolean }) {
  const [dirty, setDirty] = useState(startDirty)
  const save = async () => {
    if (refuse[id]) throw new Error('The server refused it.')
    setDirty(false)
  }
  useDraftPart({ id, area: id, label, dirty, save, discard: () => setDirty(false) })
  return <span data-testid={`dirty-${id}`}>{String(dirty)}</span>
}

interface DraftProps {
  readonly id: 'body' | 'advanced'
  readonly label: string
  readonly dirty: boolean
  readonly samePage?: SamePageRule
  readonly testId: string
}

function Draft({ id, label, dirty, samePage = sameLimits, testId }: DraftProps) {
  return (
    <DraftProvider areas={[{ id, label }]}>
      <LeaveGuard name="Limits" samePage={samePage} dialogTestId={testId}>
        <Part id={id} label={label} startDirty={dirty} />
      </LeaveGuard>
    </DraftProvider>
  )
}

function Moves() {
  const navigate = useLeaveNavigate()
  const unsaved = useLeaveScopeDirty()
  const stop = (event: MouseEvent) => { event.preventDefault(); reached() }
  return (
    <div>
      <a href="/settings/about" onClick={stop}>About</a>
      <button type="button" onClick={() => navigate('/chat')}>Chat</button>
      <span data-testid="scope-dirty">{String(unsaved)}</span>
    </div>
  )
}

function renderPage({ body = true, advanced = true, advancedRule }: { body?: boolean; advanced?: boolean; advancedRule?: SamePageRule } = {}) {
  const page = (children: ReactNode) => <LeaveScope>{children}</LeaveScope>
  render(page(
    <>
      <Draft id="body" label="Spend" dirty={body} testId="section-leave" />
      <Draft id="advanced" label="Advanced" dirty={advanced} samePage={advancedRule} testId="advanced-leave" />
      <Moves />
    </>,
  ))
}

/** As a page does once it has deleted or created the thing it edits: put the draft back, then go when it reads as clean. */
function LeavesOnceClean() {
  const navigate = useLeaveNavigate()
  const { dirty, discardAll } = useDraft()
  const [going, setGoing] = useState(false)
  useEffect(() => {
    if (!going || dirty) return
    setGoing(false)
    navigate('/chat')
  }, [going, dirty, navigate])
  return <button type="button" onClick={() => { discardAll(); setGoing(true) }}>Delete</button>
}

const dialogs = () => [...screen.queryAllByTestId('section-leave'), ...screen.queryAllByTestId('advanced-leave')]

beforeEach(() => {
  nav.push.mockClear()
  reached.mockClear()
  refuse.body = false
  refuse.advanced = false
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('a page with two drafts', () => {
  it('asks one question that names every unsaved area, in the first unsaved draft’s words', () => {
    renderPage()
    fireEvent.click(screen.getByText('About'))
    expect(dialogs()).toHaveLength(1)
    expect(screen.getByTestId('section-leave')).toBeInTheDocument()
    expect(screen.getByText('Limits has unsaved changes on Spend and Advanced. Save them before you leave?')).toBeInTheDocument()
    expect(reached).not.toHaveBeenCalled()
  })

  it('names only the draft with unsaved changes, under its own test id', () => {
    renderPage({ body: false })
    expect(screen.getByTestId('scope-dirty')).toHaveTextContent('true')
    fireEvent.click(screen.getByText('About'))
    expect(screen.getByTestId('advanced-leave')).toBeInTheDocument()
    expect(screen.getByText('Limits has unsaved changes on Advanced. Save them before you leave?')).toBeInTheDocument()
  })

  it('Save saves both drafts, then goes', async () => {
    renderPage()
    fireEvent.click(screen.getByText('Chat'))
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Save' })) })
    expect(screen.getByTestId('dirty-body')).toHaveTextContent('false')
    expect(screen.getByTestId('dirty-advanced')).toHaveTextContent('false')
    expect(nav.push).toHaveBeenCalledWith('/chat')
  })

  it('a Save refused for one draft still saves the other, and stays', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    refuse.body = true
    renderPage()
    fireEvent.click(screen.getByText('Chat'))
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Save' })) })
    expect(screen.getByTestId('dirty-body')).toHaveTextContent('true')
    expect(screen.getByTestId('dirty-advanced')).toHaveTextContent('false')
    expect(nav.push).not.toHaveBeenCalled()
  })

  it('Discard puts both drafts back, then goes', async () => {
    renderPage()
    fireEvent.click(screen.getByText('Chat'))
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Discard' })) })
    expect(screen.getByTestId('dirty-body')).toHaveTextContent('false')
    expect(screen.getByTestId('dirty-advanced')).toHaveTextContent('false')
    expect(nav.push).toHaveBeenCalledWith('/chat')
  })

  it('Stay keeps both drafts and goes nowhere', () => {
    renderPage()
    fireEvent.click(screen.getByText('About'))
    fireEvent.click(screen.getByRole('button', { name: 'Stay' }))
    expect(screen.getByTestId('dirty-body')).toHaveTextContent('true')
    expect(screen.getByTestId('dirty-advanced')).toHaveTextContent('true')
    expect(nav.push).not.toHaveBeenCalled()
    expect(reached).not.toHaveBeenCalled()
  })

  it('asks when the move leaves the page of any unsaved draft, even if another calls it its own', () => {
    renderPage({ advancedRule: everywhere })
    fireEvent.click(screen.getByText('About'))
    expect(dialogs()).toHaveLength(1)
    expect(reached).not.toHaveBeenCalled()
  })

  it('lets the move through when no unsaved draft leaves its page', () => {
    renderPage({ body: false, advancedRule: everywhere })
    fireEvent.click(screen.getByText('About'))
    expect(dialogs()).toHaveLength(0)
    expect(reached).toHaveBeenCalledOnce()
  })
})

describe('a move the page makes from code as its draft turns clean', () => {
  it('goes without asking: the move is judged on the draft as the page last drew it', async () => {
    render(
      <DraftProvider areas={[{ id: 'body', label: 'Spend' }]}>
        <LeaveGuard name="Limits" samePage={sameLimits} dialogTestId="section-leave">
          <Part id="body" label="Spend" startDirty />
          <LeavesOnceClean />
        </LeaveGuard>
      </DraftProvider>,
    )
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Delete' })) })
    expect(nav.push).toHaveBeenCalledWith('/chat')
    expect(nav.push).toHaveBeenCalledTimes(1)
    expect(dialogs()).toHaveLength(0)
  })

  it('still asks when the draft is unsaved as the move is made', () => {
    renderPage({ advanced: false })
    fireEvent.click(screen.getByRole('button', { name: 'Chat' }))
    expect(dialogs()).toHaveLength(1)
    expect(nav.push).not.toHaveBeenCalled()
  })
})
