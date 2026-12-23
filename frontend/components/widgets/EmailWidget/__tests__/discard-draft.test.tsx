/** PRD-315 8.5: Discard asks in the page when the draft has something in it, and names it by its subject. */
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { EmailComposer } from '../EmailComposer'

const discard = () => fireEvent.click(screen.getAllByRole('button', { name: 'Discard' })[0])
const answer = async (name: string) => fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name }))

describe('Discard on an email draft', () => {
  it('throws an empty draft away at once', () => {
    const onDiscard = vi.fn()
    render(<EmailComposer onDiscard={onDiscard} />)
    discard()
    expect(onDiscard).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('alertdialog')).toBeNull()
  })

  it('asks by subject before it throws a written one away', async () => {
    const onDiscard = vi.fn()
    render(<EmailComposer onDiscard={onDiscard} />)
    fireEvent.change(screen.getByPlaceholderText('Subject'), { target: { value: 'October invoice' } })
    discard()
    expect(await screen.findByRole('alertdialog')).toHaveTextContent('Discard the draft "October invoice"?')
    expect(onDiscard).not.toHaveBeenCalled()

    await answer('Discard')
    await waitFor(() => expect(onDiscard).toHaveBeenCalledTimes(1))
  })

  it('keeps what is written on Keep writing', async () => {
    const onDiscard = vi.fn()
    render(<EmailComposer onDiscard={onDiscard} />)
    fireEvent.change(screen.getByPlaceholderText('Write your message...'), { target: { value: 'Hello' } })
    discard()
    expect(await screen.findByRole('alertdialog')).toHaveTextContent('Discard this draft?')
    await answer('Keep writing')
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(onDiscard).not.toHaveBeenCalled()
    expect(screen.getByPlaceholderText('Write your message...')).toHaveValue('Hello')
  })
})
