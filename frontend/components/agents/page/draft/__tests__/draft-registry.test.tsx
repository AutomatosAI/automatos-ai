/**
 * PRD-291 US-105 — one Save for every unsaved part: it runs each dirty part, does not stop at a failure,
 * leaves the failed part dirty and names it; Discard puts every part back; the tab marks follow the parts.
 */
import { useState } from 'react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import type { AgentPageTab } from '@/lib/agents/agent-address'
import { DraftProvider, useDraft, useDraftPart } from '../draft-registry'
import { DraftRefusal, dirtyTabsOf, refusalOf, saveParts } from '../draft-model'
import type { DraftPart } from '../draft-model'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

/** A part that holds a value and saves it, or fails, through a stand-in call. */
function Part({ id, tab, label, fail }: { id: string; tab: AgentPageTab; label: string; fail?: unknown }) {
  const [value, setValue] = useState('a')
  const [saved, setSaved] = useState('a')
  useDraftPart({
    id, tab, label, dirty: value !== saved,
    save: async () => {
      if (fail) throw fail
      setSaved(value)
    },
    discard: () => setValue(saved),
  })
  return (
    <div>
      <button type="button" onClick={() => setValue('b')}>change {id}</button>
      <span data-testid={`value-${id}`}>{value}</span>
    </div>
  )
}

function Readout() {
  const draft = useDraft()
  return (
    <div>
      <span data-testid="dirty">{String(draft.dirty)}</span>
      <span data-testid="tabs">{draft.dirtyTabs.join(',')}</span>
      <span data-testid="failure">{draft.failure ?? ''}</span>
      <button type="button" onClick={() => { void draft.saveAll() }}>save all</button>
      <button type="button" onClick={draft.discardAll}>discard all</button>
    </div>
  )
}

function renderTwoParts(fail?: unknown) {
  render(
    <DraftProvider>
      <Part id="settings" tab="general" label="General" />
      <Part id="persona" tab="persona" label="Persona" fail={fail} />
      <Readout />
    </DraftProvider>,
  )
}

describe('DraftProvider', () => {
  it('has nothing unsaved until a part changes, then marks its tab', () => {
    renderTwoParts()
    expect(screen.getByTestId('dirty')).toHaveTextContent('false')
    fireEvent.click(screen.getByText('change persona'))
    expect(screen.getByTestId('dirty')).toHaveTextContent('true')
    expect(screen.getByTestId('tabs')).toHaveTextContent('persona')
  })

  it('saves the part that works, keeps the failed one dirty and names it', async () => {
    renderTwoParts(new Error('boom'))
    vi.spyOn(console, 'error').mockImplementation(() => {})
    fireEvent.click(screen.getByText('change settings'))
    fireEvent.click(screen.getByText('change persona'))
    expect(screen.getByTestId('tabs')).toHaveTextContent('general,persona')
    await act(async () => { fireEvent.click(screen.getByText('save all')) })
    expect(screen.getByTestId('tabs')).toHaveTextContent(/^persona$/)
    expect(screen.getByTestId('failure')).toHaveTextContent('Persona was not saved. Everything else was saved.')
  })

  it('puts every part back on Discard', () => {
    renderTwoParts()
    fireEvent.click(screen.getByText('change settings'))
    fireEvent.click(screen.getByText('change persona'))
    fireEvent.click(screen.getByText('discard all'))
    expect(screen.getByTestId('value-settings')).toHaveTextContent('a')
    expect(screen.getByTestId('value-persona')).toHaveTextContent('a')
    expect(screen.getByTestId('dirty')).toHaveTextContent('false')
  })
})

function part(id: string, overrides: Partial<DraftPart> = {}): DraftPart {
  return { id, tab: 'general', label: id, dirty: true, save: vi.fn(async () => {}), discard: vi.fn(), ...overrides }
}

describe('saveParts', () => {
  it('runs every dirty part past a failure and skips the clean ones', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    const first = part('General', { save: vi.fn(async () => { throw new Error('down') }) })
    const second = part('Persona')
    const clean = part('Heartbeat', { dirty: false })
    const outcome = await saveParts([first, second, clean])
    expect(second.save).toHaveBeenCalledOnce()
    expect(clean.save).not.toHaveBeenCalled()
    expect(outcome).toEqual({ failed: ['General'], message: 'General was not saved. Everything else was saved.' })
  })

  it("says the server's reason for a refusal, never for a server failure", async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    const refused = Object.assign(new Error('Agent with this name already exists'), { status: 400 })
    const broken = Object.assign(new Error('Traceback: db at 10.0.0.3'), { status: 500 })
    const outcome = await saveParts([part('General', { save: async () => { throw refused } }), part('Persona', { save: async () => { throw broken } })])
    expect(outcome.message).toBe('General was not saved: Agent with this name already exists. Persona was not saved.')
  })

  it('reports nothing when everything saved', async () => {
    expect(await saveParts([part('General')])).toEqual({ failed: [], message: null })
  })

  it("shows a part's own refusal as written", () => {
    expect(refusalOf(new DraftRefusal('Agent name is required'))).toBe('Agent name is required')
    expect(refusalOf(new Error('x'))).toBeNull()
  })
})

describe('dirtyTabsOf', () => {
  it('lists the dirty tabs once, in the tab row order, a part spanning tabs included', () => {
    expect(dirtyTabsOf([
      { tab: 'tools', dirty: true },
      { tab: ['general', 'model'], dirty: true },
      { tab: 'persona', dirty: false },
      { tab: 'general', dirty: true },
    ])).toEqual(['general', 'model', 'tools'])
  })
})
