/**
 * PRD-293 §4.7, D32 — a secret's row in its three states. Set: "Set", when and by whom, Replace and Remove.
 * Replacing: an empty field with its own Save key and Cancel. Not set: "Not set" and the empty field. The part
 * takes no value, so none is ever drawn; a saved new value leaves no trace in the page. Remove asks once before
 * it calls back. Read-only: the state, no field and no button.
 */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { SecretField, type SecretFieldProps } from '../secret-field'

const TYPED = 'typed-new-value'

function renderSecret(overrides: Partial<SecretFieldProps> = {}) {
  const props: SecretFieldProps = {
    label: 'API key',
    isSet: true,
    setAt: '2026-10-12T12:00:00Z',
    setBy: 'Mara Ilves',
    onSave: vi.fn().mockResolvedValue(undefined),
    onRemove: vi.fn().mockResolvedValue(undefined),
    ...overrides,
  }
  return { props, ...render(<SecretField {...props} />) }
}

function newValueField(): HTMLInputElement {
  return screen.getByLabelText('New value for API key') as HTMLInputElement
}

afterEach(() => {
  cleanup()
})

describe('a secret a link names', () => {
  it('carries the anchor of its setting (PRD-315 1.11)', () => {
    renderSecret({ id: 'setting-voice.api_key' })
    expect(document.getElementById('setting-voice.api_key')).toContainElement(screen.getByTestId('secret-state'))
  })
})

describe('a secret that is set', () => {
  it('shows "Set", when and by whom, Replace and Remove, and no field', () => {
    const { container } = renderSecret()
    expect(screen.getByTestId('secret-state')).toHaveTextContent('Set')
    expect(screen.getByTestId('secret-when')).toHaveTextContent('12 October 2026 by Mara Ilves')
    expect(screen.getByRole('button', { name: 'Replace' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Remove' })).toBeEnabled()
    expect(container.querySelector('input')).toBeNull()
  })

  it('shows what it has of when and by whom', () => {
    renderSecret({ setBy: null })
    expect(screen.getByTestId('secret-when')).toHaveTextContent(/^12 October 2026$/)
  })
})

describe('replacing', () => {
  it('opens an empty password field with its own Save key and Cancel', () => {
    renderSecret()
    fireEvent.click(screen.getByRole('button', { name: 'Replace' }))
    const field = newValueField()
    expect(field).toHaveAttribute('type', 'password')
    expect(field).toHaveValue('')
    expect(screen.getByRole('button', { name: 'Save key' })).toBeDisabled()
    expect(screen.getByText('The saved key stays in use until you save.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Replace' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByLabelText('New value for API key')).toBeNull()
  })

  it('saves the typed value on its own, then closes the field and leaves no trace of it', async () => {
    const { props, container } = renderSecret()
    fireEvent.click(screen.getByRole('button', { name: 'Replace' }))
    fireEvent.change(newValueField(), { target: { value: TYPED } })
    fireEvent.click(screen.getByRole('button', { name: 'Save key' }))
    expect(props.onSave).toHaveBeenCalledWith(TYPED)
    await waitFor(() => expect(screen.queryByLabelText('New value for API key')).toBeNull())
    expect(screen.getByRole('status')).toHaveTextContent('Saved')
    expect(container.innerHTML).not.toContain(TYPED)
  })

  it('forgets an old refusal when the field is cancelled and opened again', async () => {
    const refused = Object.assign(new Error('That key was refused by the provider.'), { status: 400 })
    renderSecret({ onSave: vi.fn().mockRejectedValue(refused) })
    fireEvent.click(screen.getByRole('button', { name: 'Replace' }))
    fireEvent.change(newValueField(), { target: { value: TYPED } })
    fireEvent.click(screen.getByRole('button', { name: 'Save key' }))
    expect(await screen.findByRole('alert')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByRole('alert')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Replace' }))
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('keeps the field and says why when the save is refused', async () => {
    const refused = Object.assign(new Error('That key was refused by the provider.'), { status: 400 })
    renderSecret({ onSave: vi.fn().mockRejectedValue(refused) })
    fireEvent.click(screen.getByRole('button', { name: 'Replace' }))
    fireEvent.change(newValueField(), { target: { value: TYPED } })
    fireEvent.click(screen.getByRole('button', { name: 'Save key' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('That key was refused by the provider.')
    expect(newValueField()).toBeInTheDocument()
  })
})

describe('a secret that is not set', () => {
  it('shows "Not set" and the empty field, with no Cancel, Replace or Remove', () => {
    renderSecret({ isSet: false, setAt: null, setBy: null })
    expect(screen.getByTestId('secret-state')).toHaveTextContent('Not set')
    expect(newValueField()).toHaveValue('')
    expect(screen.getByRole('button', { name: 'Save key' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Cancel' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Replace' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Remove' })).toBeNull()
    expect(screen.queryByTestId('secret-when')).toBeNull()
  })
})

describe('Remove', () => {
  it('asks once before it calls back', async () => {
    const { props } = renderSecret()
    fireEvent.click(screen.getByRole('button', { name: 'Remove' }))
    expect(props.onRemove).not.toHaveBeenCalled()
    const confirm = screen.getByTestId('remove-secret-confirm')
    expect(within(confirm).getByText('Remove API key?')).toBeInTheDocument()
    fireEvent.click(within(confirm).getByRole('button', { name: 'Remove' }))
    await act(async () => undefined)
    expect(props.onRemove).toHaveBeenCalledTimes(1)
  })

  it('carries the caller’s warning line in the question, and no line where none is given', () => {
    renderSecret({ removeWarning: 'Every workspace without its own key loses this provider.' })
    fireEvent.click(screen.getByRole('button', { name: 'Remove' }))
    expect(screen.getByTestId('remove-secret-warning')).toHaveTextContent('Every workspace without its own key loses this provider.')
    cleanup()

    renderSecret()
    fireEvent.click(screen.getByRole('button', { name: 'Remove' }))
    expect(screen.getByTestId('remove-secret-confirm')).toBeInTheDocument()
    expect(screen.queryByTestId('remove-secret-warning')).toBeNull()
  })

  it('closes the question once it is removed', async () => {
    renderSecret()
    fireEvent.click(screen.getByRole('button', { name: 'Remove' }))
    fireEvent.click(within(screen.getByTestId('remove-secret-confirm')).getByRole('button', { name: 'Remove' }))
    await waitFor(() => expect(screen.queryByTestId('remove-secret-confirm')).toBeNull())
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('keeps the question open and says why in it when the server refuses; closed, the refusal is forgotten', async () => {
    const refused = Object.assign(new Error('Only an owner can remove this key.'), { status: 403 })
    renderSecret({ onRemove: vi.fn().mockRejectedValue(refused) })
    fireEvent.click(screen.getByRole('button', { name: 'Remove' }))
    const confirm = within(screen.getByTestId('remove-secret-confirm'))
    fireEvent.click(confirm.getByRole('button', { name: 'Remove' }))
    expect(await confirm.findByRole('alert')).toHaveTextContent('Only an owner can remove this key.')
    await waitFor(() => expect(confirm.getByRole('button', { name: 'Cancel' })).toBeEnabled())
    fireEvent.click(confirm.getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByTestId('remove-secret-confirm')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Remove' }))
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('does nothing when the question is cancelled', () => {
    const { props } = renderSecret()
    fireEvent.click(screen.getByRole('button', { name: 'Remove' }))
    fireEvent.click(within(screen.getByTestId('remove-secret-confirm')).getByRole('button', { name: 'Cancel' }))
    expect(props.onRemove).not.toHaveBeenCalled()
    expect(screen.queryByTestId('remove-secret-confirm')).toBeNull()
  })
})

describe('read-only', () => {
  it('shows the state and when, with no field and no button', () => {
    const { container } = renderSecret({ readOnly: true })
    expect(screen.getByTestId('secret-state')).toHaveTextContent('Set')
    expect(screen.getByTestId('secret-when')).toBeInTheDocument()
    expect(screen.queryByRole('button')).toBeNull()
    expect(container.querySelector('input')).toBeNull()
  })

  it('shows no field for a secret that is not set either', () => {
    const { container } = renderSecret({ readOnly: true, isSet: false })
    expect(screen.getByTestId('secret-state')).toHaveTextContent('Not set')
    expect(container.querySelector('input')).toBeNull()
  })
})
