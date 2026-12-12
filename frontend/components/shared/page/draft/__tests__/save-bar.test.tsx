/**
 * PRD-293 US-401 — the shared Save bar and head Save on a page that is not the agent page: its areas and labels
 * are the page's own, where the changes are is said in the page's words, the test ids default to neutral ones,
 * and someone who may not edit gets neither.
 */
import { useState } from 'react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { DraftProvider, useDraftPart } from '../draft-registry'
import type { DraftArea } from '../draft-registry'
import { SaveBar, SaveButton } from '../save-bar'
import type { SaveBarProps } from '../save-bar'

const CARDS: readonly DraftArea[] = [
  { id: 'model', label: 'Model' },
  { id: 'writing', label: 'How Auto writes' },
  { id: 'advanced', label: 'Advanced' },
]

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

function Card({ id, label, fail }: { id: string; label: string; fail?: boolean }) {
  const [value, setValue] = useState('a')
  const [saved, setSaved] = useState('a')
  useDraftPart({
    id, area: id, label, dirty: value !== saved,
    save: async () => {
      if (fail) throw new Error('down')
      setSaved(value)
    },
    discard: () => setValue(saved),
  })
  return <button type="button" onClick={() => setValue('b')}>change {id}</button>
}

function renderPage(bar: Partial<SaveBarProps> = {}, canEdit = true) {
  render(
    <DraftProvider areas={CARDS}>
      <Card id="advanced" label="Advanced" />
      <Card id="model" label="Model" fail={bar.testId === 'failing'} />
      <SaveButton canEdit={canEdit} />
      <SaveBar canEdit={canEdit} {...bar} />
    </DraftProvider>,
  )
}

describe('SaveBar on a page of its own', () => {
  it('is not drawn while nothing is unsaved; the head Save is drawn but off', () => {
    renderPage()
    expect(screen.queryByTestId('save-bar')).toBeNull()
    expect(screen.getByTestId('save-button')).toBeDisabled()
  })

  it("names the dirty areas by the page's labels, in the page's order", () => {
    renderPage()
    fireEvent.click(screen.getByText('change advanced'))
    fireEvent.click(screen.getByText('change model'))
    const bar = screen.getByRole('region', { name: 'Unsaved changes' })
    expect(bar).toHaveAttribute('data-testid', 'save-bar')
    expect(bar).toHaveTextContent('on Model and Advanced')
    expect(screen.getByTestId('save-button')).toBeEnabled()
  })

  it("says where the changes are in the page's own words, with its own test id and padding", () => {
    renderPage({ describe: (labels) => `${labels.length} change on Auto: ${labels.join(', ')}`, testId: 'settings-save-bar', className: 'md:px-8' })
    fireEvent.click(screen.getByText('change model'))
    const bar = screen.getByTestId('settings-save-bar')
    expect(bar).toHaveTextContent('1 change on Auto: Model')
    expect(bar).toHaveClass('md:px-8')
    expect(bar).not.toHaveClass('md:px-10')
  })

  it('takes its words from the page', () => {
    renderPage({ words: { save: 'Save changes', discard: 'Reset', unsaved: 'Not saved yet' } })
    fireEvent.click(screen.getByText('change model'))
    const bar = screen.getByRole('region', { name: 'Not saved yet' })
    expect(bar).toHaveTextContent('Not saved yet')
    expect(screen.getByRole('button', { name: 'Reset' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Save changes' })).toBeInTheDocument()
  })

  it('Discard puts every part back and the bar goes', () => {
    renderPage()
    fireEvent.click(screen.getByText('change model'))
    fireEvent.click(screen.getByRole('button', { name: 'Discard' }))
    expect(screen.queryByTestId('save-bar')).toBeNull()
  })

  it("keeps a failed part's sentence on the bar, naming it by its label", async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    renderPage({ testId: 'failing' })
    fireEvent.click(screen.getByText('change model'))
    fireEvent.click(screen.getByText('change advanced'))
    await act(async () => { fireEvent.click(screen.getByTestId('save-button')) })
    const bar = screen.getByTestId('failing')
    expect(bar).toHaveTextContent('Model was not saved. Everything else was saved.')
    expect(bar).toHaveTextContent('on Model')
    expect(bar).not.toHaveTextContent('Advanced')
  })

  it('draws neither the bar nor the head Save for someone who may not edit', () => {
    renderPage({}, false)
    fireEvent.click(screen.getByText('change model'))
    expect(screen.queryByTestId('save-bar')).toBeNull()
    expect(screen.queryByTestId('save-button')).toBeNull()
  })
})

/** A part that cannot be saved as it stands (PRD-301: a look that does not read). */
function BlockedCard({ save }: { readonly save: () => Promise<void> }) {
  const [value, setValue] = useState('a')
  useDraftPart({
    id: 'look', area: 'model', label: 'Look', dirty: value !== 'a',
    blocked: value === 'unreadable' ? 'Save is off: one colour pair does not read.' : null,
    save, discard: () => setValue('a'),
  })
  return (
    <>
      <button type="button" onClick={() => setValue('unreadable')}>make it unreadable</button>
      <button type="button" onClick={() => setValue('readable')}>make it readable</button>
    </>
  )
}

describe('a part that says why it cannot be saved (PRD-301)', () => {
  function renderBlocked(save: () => Promise<void>) {
    render(
      <DraftProvider areas={CARDS}>
        <BlockedCard save={save} />
        <SaveButton canEdit />
        <SaveBar canEdit />
      </DraftProvider>,
    )
  }

  it('turns Save off on the bar and in the head, and the bar says why', () => {
    const save = vi.fn(async () => undefined)
    renderBlocked(save)
    fireEvent.click(screen.getByText('make it unreadable'))
    const bar = screen.getByTestId('save-bar')
    expect(bar).toHaveTextContent('Save is off: one colour pair does not read.')
    expect(screen.getAllByRole('button', { name: 'Save' }).every((button) => (button as HTMLButtonElement).disabled)).toBe(true)
    expect(screen.getByRole('button', { name: 'Discard' })).toBeEnabled()
  })

  it('turns Save back on once the reason goes', () => {
    renderBlocked(vi.fn(async () => undefined))
    fireEvent.click(screen.getByText('make it unreadable'))
    fireEvent.click(screen.getByText('make it readable'))
    expect(screen.queryByTestId('save-bar-blocked')).toBeNull()
    expect(screen.getByTestId('save-button')).toBeEnabled()
  })
})
