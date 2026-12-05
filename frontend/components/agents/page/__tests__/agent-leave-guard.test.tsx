/**
 * PRD-291 US-105 — leaving the agent page with unsaved changes asks once (Save, Discard or Stay): for a link
 * anywhere in the app, and for closing the browser tab; a link to another of this agent's tabs does not ask.
 * The agent page's guard is the shared one (PRD-293 US-401) with the agent's rule and words (agent-draft.tsx).
 */
import { useState } from 'react'
import type { MouseEvent } from 'react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const nav = vi.hoisted(() => ({ push: vi.fn(), pathname: '/agents/12/model' }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push, replace: vi.fn() }),
  usePathname: () => nav.pathname,
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { useLeaveNavigate } from '@/components/shared/page/draft/leave-guard'
import { AgentDraftProvider, AgentLeaveGuard } from '../agent-draft'

const reached = vi.fn()

function DirtyPart({ startDirty }: { startDirty: boolean }) {
  const [dirty, setDirty] = useState(startDirty)
  useDraftPart({ id: 'persona', area: 'persona', label: 'Persona', dirty, save: async () => setDirty(false), discard: () => setDirty(false) })
  return (
    <span>
      <span data-testid="part-dirty">{String(dirty)}</span>
      <button type="button" onClick={() => setDirty(true)}>change</button>
    </span>
  )
}

function browserBack() {
  act(() => { window.dispatchEvent(new PopStateEvent('popstate')) })
}

function Links() {
  const navigate = useLeaveNavigate()
  const stop = (event: MouseEvent) => { event.preventDefault(); reached() }
  return (
    <div>
      <a href="/documents" onClick={stop}>Knowledge Base</a>
      <a href="/agents/12/persona" onClick={stop}>Persona tab</a>
      <button type="button" onClick={() => navigate('/agents/13')}>Research</button>
    </div>
  )
}

function renderGuard(startDirty = true) {
  render(
    <AgentDraftProvider>
      <AgentLeaveGuard agentName="Invoice Desk">
        <DirtyPart startDirty={startDirty} />
        <Links />
      </AgentLeaveGuard>
    </AgentDraftProvider>,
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

describe('LeaveGuard', () => {
  it('asks before a link to another page, and the click never reaches the link', () => {
    renderGuard()
    fireEvent.click(screen.getByText('Knowledge Base'))
    expect(screen.getByTestId('agent-leave-dialog')).toBeInTheDocument()
    expect(screen.getByText('Leave with unsaved changes?')).toBeInTheDocument()
    expect(screen.getByText('Invoice Desk has unsaved changes on Persona. Save them before you leave?')).toBeInTheDocument()
    expect(reached).not.toHaveBeenCalled()
  })

  it("lets a link to another of this agent's tabs through without asking", () => {
    renderGuard()
    fireEvent.click(screen.getByText('Persona tab'))
    expect(screen.queryByText('Leave with unsaved changes?')).toBeNull()
    expect(reached).toHaveBeenCalledOnce()
  })

  it('lets every link through when nothing is unsaved', () => {
    renderGuard(false)
    fireEvent.click(screen.getByText('Knowledge Base'))
    expect(screen.queryByText('Leave with unsaved changes?')).toBeNull()
    expect(reached).toHaveBeenCalledOnce()
  })

  it('Discard puts the change back and goes', () => {
    renderGuard()
    fireEvent.click(screen.getByText('Knowledge Base'))
    fireEvent.click(screen.getByRole('button', { name: 'Discard' }))
    expect(screen.getByTestId('part-dirty')).toHaveTextContent('false')
    expect(nav.push).toHaveBeenCalledWith('/documents')
  })

  it('Stay keeps the change and goes nowhere', () => {
    renderGuard()
    fireEvent.click(screen.getByText('Knowledge Base'))
    fireEvent.click(screen.getByRole('button', { name: 'Stay' }))
    expect(screen.getByTestId('part-dirty')).toHaveTextContent('true')
    expect(nav.push).not.toHaveBeenCalled()
  })

  it('Save saves, then goes where the guarded navigate was sent', async () => {
    renderGuard()
    fireEvent.click(screen.getByText('Research'))
    expect(nav.push).not.toHaveBeenCalled()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Save' })) })
    expect(screen.getByTestId('part-dirty')).toHaveTextContent('false')
    expect(nav.push).toHaveBeenCalledWith('/agents/13')
  })

  it.each(['Save', 'Discard'])('asks again on a later Back after %s went back while the page was clean', async (choice) => {
    const back = vi.spyOn(window.history, 'back').mockImplementation(() => undefined)
    vi.spyOn(window.history, 'pushState').mockImplementation(() => undefined)
    renderGuard()
    browserBack()
    expect(screen.getByText('Leave with unsaved changes?')).toBeInTheDocument()

    await act(async () => { fireEvent.click(screen.getByRole('button', { name: choice })) })
    expect(back).toHaveBeenCalledOnce()
    expect(screen.getByTestId('part-dirty')).toHaveTextContent('false')
    browserBack() // the guard's own Back arrives after the page went clean and its listener was removed

    fireEvent.click(screen.getByText('change'))
    browserBack()
    expect(screen.getByText('Leave with unsaved changes?')).toBeInTheDocument()
  })

  it('asks the browser to confirm closing or reloading the tab', () => {
    renderGuard()
    const event = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(event)
    expect(event.defaultPrevented).toBe(true)
  })
})
