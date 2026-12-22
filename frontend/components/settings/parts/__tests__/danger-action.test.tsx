/**
 * PRD-293 §4.5 — a dangerous action: the block's button opens the confirm box, which lists what will change (the
 * list the section passes in) and keeps its button disabled until the box is ticked. Confirming does the action
 * and closes the box; a refusal keeps it open and says why; Cancel does nothing; the tick is cleared each time.
 */
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ConfirmWords } from '../confirm-with-tick'
import { DangerAction } from '../danger-action'

const WORDS: ConfirmWords = {
  title: 'Reset Limits to their defaults?',
  intro: '2 settings go back to their defaults:',
  changes: ['Daily spend limit', 'Requests a minute'],
  note: 'This takes effect at once.',
  tickLabel: 'I understand that these settings go back to their defaults.',
  confirmLabel: 'Reset',
}

function renderDanger(onConfirm: () => Promise<void>) {
  return render(
    <DangerAction
      title="Reset this section"
      description="2 settings go back to their defaults. You are asked first."
      actionLabel="Reset this section"
      confirm={WORDS}
      onConfirm={onConfirm}
      testId="danger"
    />,
  )
}

function openConfirm() {
  fireEvent.click(screen.getByRole('button', { name: 'Reset this section' }))
  return within(screen.getByTestId('confirm-with-tick'))
}

afterEach(() => {
  cleanup()
})

describe('a dangerous action', () => {
  it('draws its block with the title, the line and the button', () => {
    renderDanger(vi.fn())
    const block = within(screen.getByTestId('danger'))
    expect(block.getByRole('heading', { name: 'Reset this section' })).toBeInTheDocument()
    expect(block.getByText('2 settings go back to their defaults. You are asked first.')).toBeInTheDocument()
    expect(screen.queryByTestId('confirm-with-tick')).toBeNull()
  })

  it('lists what will change, and keeps its button disabled until the box is ticked', () => {
    const onConfirm = vi.fn().mockResolvedValue(undefined)
    renderDanger(onConfirm)
    const box = openConfirm()
    expect(box.getByText(WORDS.title)).toBeInTheDocument()
    const items = within(box.getByTestId('confirm-changes')).getAllByRole('listitem').map((item) => item.textContent)
    expect(items).toEqual(['Daily spend limit', 'Requests a minute'])
    expect(box.getByText('This takes effect at once.')).toBeInTheDocument()
    const confirm = box.getByRole('button', { name: 'Reset' })
    expect(confirm).toBeDisabled()
    fireEvent.click(confirm)
    expect(onConfirm).not.toHaveBeenCalled()
    fireEvent.click(box.getByRole('checkbox', { name: WORDS.tickLabel }))
    expect(confirm).toBeEnabled()
  })

  it('does the action once ticked and confirmed, then closes the box', async () => {
    const onConfirm = vi.fn().mockResolvedValue(undefined)
    renderDanger(onConfirm)
    const box = openConfirm()
    fireEvent.click(box.getByRole('checkbox', { name: WORDS.tickLabel }))
    fireEvent.click(box.getByRole('button', { name: 'Reset' }))
    expect(onConfirm).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(screen.queryByTestId('confirm-with-tick')).toBeNull())
  })

  it('stays open and says why when the action is refused', async () => {
    const refused = Object.assign(new Error('Only the operator can reset Limits.'), { status: 403 })
    renderDanger(vi.fn().mockRejectedValue(refused))
    const box = openConfirm()
    fireEvent.click(box.getByRole('checkbox', { name: WORDS.tickLabel }))
    fireEvent.click(box.getByRole('button', { name: 'Reset' }))
    expect(await box.findByRole('alert')).toHaveTextContent('Only the operator can reset Limits.')
    expect(screen.getByTestId('confirm-with-tick')).toBeInTheDocument()
  })

  it('forgets an old refusal when it opens again', async () => {
    const refused = Object.assign(new Error('Only the operator can reset Limits.'), { status: 403 })
    renderDanger(vi.fn().mockRejectedValue(refused))
    const box = openConfirm()
    fireEvent.click(box.getByRole('checkbox', { name: WORDS.tickLabel }))
    fireEvent.click(box.getByRole('button', { name: 'Reset' }))
    expect(await box.findByRole('alert')).toBeInTheDocument()
    fireEvent.click(box.getByRole('button', { name: 'Cancel' }))
    expect(openConfirm().queryByRole('alert')).toBeNull()
  })

  it('calls onOpen each time the box opens, and never on Cancel', () => {
    const onOpen = vi.fn()
    render(
      <DangerAction
        title="Reset this section" description="You are asked first." actionLabel="Reset this section"
        confirm={WORDS} onConfirm={vi.fn()} onOpen={onOpen}
      />,
    )
    expect(onOpen).not.toHaveBeenCalled()
    const box = openConfirm()
    expect(onOpen).toHaveBeenCalledTimes(1)
    fireEvent.click(box.getByRole('button', { name: 'Cancel' }))
    expect(onOpen).toHaveBeenCalledTimes(1)
    openConfirm()
    expect(onOpen).toHaveBeenCalledTimes(2)
  })

  it('keeps the confirm button waiting, even when ticked, while what it lists is being read', () => {
    const onConfirm = vi.fn()
    const view = render(
      <DangerAction
        title="Reset this section" description="You are asked first." actionLabel="Reset this section"
        confirm={WORDS} onConfirm={onConfirm} waiting
      />,
    )
    const box = openConfirm()
    fireEvent.click(box.getByRole('checkbox', { name: WORDS.tickLabel }))
    expect(box.getByRole('button', { name: 'Reset' })).toBeDisabled()
    view.rerender(
      <DangerAction
        title="Reset this section" description="You are asked first." actionLabel="Reset this section"
        confirm={WORDS} onConfirm={onConfirm} waiting={false}
      />,
    )
    expect(within(screen.getByTestId('confirm-with-tick')).getByRole('button', { name: 'Reset' })).toBeEnabled()
  })

  it('does nothing on Cancel, and the tick is cleared when it opens again', () => {
    const onConfirm = vi.fn()
    renderDanger(onConfirm)
    const box = openConfirm()
    fireEvent.click(box.getByRole('checkbox', { name: WORDS.tickLabel }))
    fireEvent.click(box.getByRole('button', { name: 'Cancel' }))
    expect(onConfirm).not.toHaveBeenCalled()
    expect(screen.queryByTestId('confirm-with-tick')).toBeNull()
    const again = openConfirm()
    expect(again.getByRole('checkbox', { name: WORDS.tickLabel })).toHaveAttribute('aria-checked', 'false')
    expect(again.getByRole('button', { name: 'Reset' })).toBeDisabled()
  })
})
