/**
 * PRD-291 US-105, shared by PRD-293 US-401 — one Save for every unsaved part: it runs each dirty part, does not
 * stop at a failure, leaves the failed part dirty and names it; Discard puts every part back; the dirty areas
 * follow the parts, in the page's own order, by the ids and labels the page gives.
 */
import { useState } from 'react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { DraftProvider, useDraft, useDraftPart } from '../draft-registry'
import { DraftRefusal, dirtyAreasOf, refusalOf, saveParts } from '../draft-model'
import type { DraftArea, DraftPart } from '../draft-model'

const AREAS: readonly DraftArea[] = [
  { id: 'general', label: 'General' },
  { id: 'persona', label: 'Persona' },
  { id: 'model', label: 'Model' },
  { id: 'tools', label: 'Tools' },
]

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

/** A part that holds a value and saves it, or fails, through a stand-in call. */
function Part({ id, area, label, fail }: { id: string; area: string; label: string; fail?: unknown }) {
  const [value, setValue] = useState('a')
  const [saved, setSaved] = useState('a')
  useDraftPart({
    id, area, label, dirty: value !== saved,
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
      <span data-testid="areas">{draft.dirtyAreas.join(',')}</span>
      <span data-testid="labels">{draft.dirtyLabels.join(',')}</span>
      <span data-testid="failure">{draft.failure ?? ''}</span>
      <button type="button" onClick={() => { void draft.saveAll() }}>save all</button>
      <button type="button" onClick={draft.discardAll}>discard all</button>
    </div>
  )
}

function renderTwoParts(fail?: unknown) {
  render(
    <DraftProvider areas={AREAS}>
      <Part id="settings" area="general" label="General" />
      <Part id="persona" area="persona" label="Persona" fail={fail} />
      <Readout />
    </DraftProvider>,
  )
}

describe('DraftProvider', () => {
  it('has nothing unsaved until a part changes, then marks its area by id and label', () => {
    renderTwoParts()
    expect(screen.getByTestId('dirty')).toHaveTextContent('false')
    fireEvent.click(screen.getByText('change persona'))
    expect(screen.getByTestId('dirty')).toHaveTextContent('true')
    expect(screen.getByTestId('areas')).toHaveTextContent('persona')
    expect(screen.getByTestId('labels')).toHaveTextContent('Persona')
  })

  it('saves the part that works, keeps the failed one dirty and names it', async () => {
    renderTwoParts(new Error('boom'))
    vi.spyOn(console, 'error').mockImplementation(() => {})
    fireEvent.click(screen.getByText('change settings'))
    fireEvent.click(screen.getByText('change persona'))
    expect(screen.getByTestId('areas')).toHaveTextContent('general,persona')
    await act(async () => { fireEvent.click(screen.getByText('save all')) })
    expect(screen.getByTestId('areas')).toHaveTextContent(/^persona$/)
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
  return { id, area: 'general', label: id, dirty: true, save: vi.fn(async () => {}), discard: vi.fn(), ...overrides }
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

  it('fails a part that says why it cannot be saved, with its reason, without calling it (PRD-301)', async () => {
    const blocked = part('Look', { blocked: 'one colour pair does not read' })
    const outcome = await saveParts([blocked, part('Persona')])
    expect(blocked.save).not.toHaveBeenCalled()
    expect(outcome).toEqual({ failed: ['Look'], message: 'Look was not saved: one colour pair does not read. Everything else was saved.' })
  })

  it('reports nothing when everything saved', async () => {
    expect(await saveParts([part('General')])).toEqual({ failed: [], message: null })
  })

  it("shows a part's own refusal as written", () => {
    expect(refusalOf(new DraftRefusal('Agent name is required'))).toBe('Agent name is required')
    expect(refusalOf(new Error('x'))).toBeNull()
  })
})

describe('dirtyAreasOf', () => {
  it("lists the dirty areas once, in the page's order, a part spanning areas included", () => {
    expect(dirtyAreasOf([
      { area: 'tools', dirty: true },
      { area: ['general', 'model'], dirty: true },
      { area: 'persona', dirty: false },
      { area: 'general', dirty: true },
    ], AREAS).map((area) => area.id)).toEqual(['general', 'model', 'tools'])
  })

  it('leaves out an id the page did not list', () => {
    expect(dirtyAreasOf([{ area: 'elsewhere', dirty: true }, { area: 'model', dirty: true }], AREAS))
      .toEqual([{ id: 'model', label: 'Model' }])
  })
})
