/**
 * PRD-293 US-401 — the shared leave question on a page that is not the agent page: the page's own areas,
 * its own "same page" rule (here the same Settings section) and its own words; the shared words and test id
 * where it gives none.
 */
import { useState } from 'react'
import type { MouseEvent } from 'react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const nav = vi.hoisted(() => ({ push: vi.fn(), pathname: '/settings/auto' }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push, replace: vi.fn() }),
  usePathname: () => nav.pathname,
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { DraftProvider, useDraftPart } from '../draft-registry'
import type { DraftArea } from '../draft-registry'
import { LeaveGuard, useLeaveNavigate } from '../leave-guard'
import type { LeaveGuardProps } from '../leave-guard'
import type { SamePageRule } from '../leave-decision'

const CARDS: readonly DraftArea[] = [
  { id: 'model', label: 'Model' },
  { id: 'writing', label: 'How Auto writes' },
]

/** The section is the first segment under /settings: /settings/auto and /settings/auto/advanced are one. */
const sameSection: SamePageRule = (fromPath, toPath) => {
  const section = (path: string) => (path.startsWith('/settings/') ? path.split('/')[2] : null)
  return section(fromPath) !== null && section(fromPath) === section(toPath)
}

const reached = vi.fn()
/** Whether a card's save is refused, as the server refuses it. */
const refuse = { save: false }

function Card({ id, label }: { id: string; label: string }) {
  const [dirty, setDirty] = useState(true)
  const save = async () => {
    if (refuse.save) throw new Error('The server refused it.')
    setDirty(false)
  }
  useDraftPart({ id, area: id, label, dirty, save, discard: () => setDirty(false) })
  return <span data-testid={`dirty-${id}`}>{String(dirty)}</span>
}

function Links() {
  const navigate = useLeaveNavigate()
  const stop = (event: MouseEvent) => { event.preventDefault(); reached() }
  return (
    <div>
      <a href="/settings/channels" onClick={stop}>Channels</a>
      <a href="/settings/auto/advanced" onClick={stop}>Advanced</a>
      <button type="button" onClick={() => navigate('/chat')}>Chat</button>
    </div>
  )
}

function renderGuard(guard: Partial<Omit<LeaveGuardProps, 'children'>> = {}) {
  render(
    <DraftProvider areas={CARDS}>
      <LeaveGuard name="Auto" samePage={sameSection} {...guard}>
        <Card id="writing" label="How Auto writes" />
        <Card id="model" label="Model" />
        <Links />
      </LeaveGuard>
    </DraftProvider>,
  )
}

beforeEach(() => {
  nav.push.mockClear()
  reached.mockClear()
  refuse.save = false
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('LeaveGuard on a page of its own', () => {
  it("asks with the shared words, the page's name and its labels in its order, under the shared test id", () => {
    renderGuard()
    fireEvent.click(screen.getByText('Channels'))
    expect(screen.getByTestId('leave-dialog')).toBeInTheDocument()
    expect(screen.getByText('Leave with unsaved changes?')).toBeInTheDocument()
    expect(screen.getByText('Auto has unsaved changes on Model and How Auto writes. Save them before you leave?')).toBeInTheDocument()
    expect(reached).not.toHaveBeenCalled()
  })

  it("lets a move its own rule calls the same page through without asking", () => {
    renderGuard()
    fireEvent.click(screen.getByText('Advanced'))
    expect(screen.queryByTestId('leave-dialog')).toBeNull()
    expect(reached).toHaveBeenCalledOnce()
  })

  it('says "This page" when the thing has no name', () => {
    renderGuard({ name: '' })
    fireEvent.click(screen.getByText('Chat'))
    expect(screen.getByText('This page has unsaved changes on Model and How Auto writes. Save them before you leave?')).toBeInTheDocument()
  })

  it("asks in the page's own words, under its own test id", () => {
    renderGuard({
      wording: { title: (name) => `Leave ${name}?`, question: (_name, labels) => `${labels.length} cards are not saved.` },
      dialogTestId: 'settings-leave-dialog',
    })
    fireEvent.click(screen.getByText('Chat'))
    expect(screen.getByTestId('settings-leave-dialog')).toBeInTheDocument()
    expect(screen.getByText('Leave Auto?')).toBeInTheDocument()
    expect(screen.getByText('2 cards are not saved.')).toBeInTheDocument()
  })

  it('Save saves every card, then goes where the guarded navigate was sent', async () => {
    renderGuard()
    fireEvent.click(screen.getByText('Chat'))
    expect(nav.push).not.toHaveBeenCalled()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Save' })) })
    expect(screen.getByTestId('dirty-model')).toHaveTextContent('false')
    expect(screen.getByTestId('dirty-writing')).toHaveTextContent('false')
    expect(nav.push).toHaveBeenCalledWith('/chat')
  })

  it('Discard puts every card back, then goes', async () => {
    renderGuard()
    fireEvent.click(screen.getByText('Chat'))
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Discard' })) })
    expect(screen.getByTestId('dirty-model')).toHaveTextContent('false')
    expect(screen.getByTestId('dirty-writing')).toHaveTextContent('false')
    expect(nav.push).toHaveBeenCalledWith('/chat')
  })

  it('a Save the server refuses keeps the changes and stays on the page', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    refuse.save = true
    renderGuard()
    fireEvent.click(screen.getByText('Chat'))
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Save' })) })
    expect(nav.push).not.toHaveBeenCalled()
    expect(screen.getByTestId('dirty-model')).toHaveTextContent('true')
    expect(screen.getByTestId('dirty-writing')).toHaveTextContent('true')
    await waitFor(() => expect(screen.queryByTestId('leave-dialog')).toBeNull())
  })

  it('asks for every move when the rule accepts none', () => {
    renderGuard({ samePage: () => false })
    fireEvent.click(screen.getByText('Advanced'))
    expect(screen.getByTestId('leave-dialog')).toBeInTheDocument()
    expect(reached).not.toHaveBeenCalled()
  })
})
