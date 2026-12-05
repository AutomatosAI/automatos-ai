/**
 * PRD-293 §4.5, §4.9, D24 — a locked row: its control is disabled and its reason is written in words. The
 * three sentences in use are the copy file's; a control the section draws as an element is disabled by the row
 * itself, and a locked switch cannot be flipped.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { LOCKED_BY_ENVIRONMENT, LOCKED_BY_OPERATOR, NOT_SUPPORTED_BY_MODEL } from '../parts-copy'
import { SettingRow } from '../setting-row'
import { SwitchRow } from '../switch-row'

afterEach(() => {
  cleanup()
})

describe('a locked row', () => {
  it('has the three sentences in use', () => {
    expect(LOCKED_BY_OPERATOR).toBe('Switched off for this install by the operator.')
    expect(NOT_SUPPORTED_BY_MODEL).toBe('This model does not support it.')
    expect(LOCKED_BY_ENVIRONMENT).toBe('Set by the environment. Locked for this install.')
  })

  it('disables a locked switch, says why, and does not save', () => {
    const onSave = vi.fn().mockResolvedValue(undefined)
    render(<SwitchRow label="Auto Live for this workspace" checked={false} onSave={onSave} lockedReason={LOCKED_BY_OPERATOR} />)
    const control = screen.getByRole('switch', { name: 'Auto Live for this workspace' })
    expect(control).toBeDisabled()
    expect(screen.getByTestId('setting-row-locked')).toHaveTextContent(LOCKED_BY_OPERATOR)
    fireEvent.click(control)
    expect(onSave).not.toHaveBeenCalled()
  })

  it('disables a control the section draws as an element', () => {
    render(
      <SettingRow label="Effort" lockedReason={NOT_SUPPORTED_BY_MODEL} control={<button type="button">Medium</button>} />,
    )
    expect(screen.getByRole('button', { name: 'Medium' })).toBeDisabled()
    expect(screen.getByText(NOT_SUPPORTED_BY_MODEL)).toBeInTheDocument()
  })

  it('tells a control drawn by a function that it is disabled', () => {
    render(
      <SettingRow
        label="Requests a minute"
        lockedReason={LOCKED_BY_ENVIRONMENT}
        control={(ids) => <input id={ids.controlId} disabled={ids.disabled} defaultValue="120" />}
      />,
    )
    expect(screen.getByLabelText('Requests a minute')).toBeDisabled()
    expect(screen.getByText(LOCKED_BY_ENVIRONMENT)).toBeInTheDocument()
  })

  it('marks only a locked row as locked', () => {
    const { rerender } = render(<SettingRow label="Effort" testId="row" control={<button type="button">Medium</button>} />)
    expect(screen.getByTestId('row')).not.toHaveAttribute('data-locked')
    expect(screen.queryByTestId('setting-row-locked')).toBeNull()
    expect(screen.getByRole('button', { name: 'Medium' })).toBeEnabled()
    rerender(<SettingRow label="Effort" testId="row" lockedReason={NOT_SUPPORTED_BY_MODEL} control={<button type="button">Medium</button>} />)
    expect(screen.getByTestId('row')).toHaveAttribute('data-locked', 'true')
  })
})
