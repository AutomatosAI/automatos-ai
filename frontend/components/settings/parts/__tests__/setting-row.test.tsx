/**
 * PRD-293 §4.5, §4.10 — a row: the label names the control, the help sits under it, and the key name is small
 * under the help, never the label. Read-only, the row draws its value as plain text and no control; an empty
 * value reads "Not set".
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { SettingRow } from '../setting-row'
import { SwitchRow } from '../switch-row'

afterEach(() => {
  cleanup()
})

function renderRow(readOnly: boolean, value?: string) {
  return render(
    <SettingRow
      label="Requests a minute"
      help="How many requests the install accepts each minute."
      keyName="api.requests_per_minute"
      readOnly={readOnly}
      value={value}
      control={(ids) => <input id={ids.controlId} aria-describedby={ids.helpId} defaultValue="120" />}
    />,
  )
}

describe('a row', () => {
  it('names its control by the label and describes it by the help', () => {
    renderRow(false)
    const input = screen.getByLabelText('Requests a minute')
    expect(input).toHaveValue('120')
    expect(input).toHaveAccessibleDescription('How many requests the install accepts each minute.')
  })

  it('shows the key name under the help, never as the label', () => {
    renderRow(false)
    expect(screen.getByText('api.requests_per_minute')).toBeInTheDocument()
    expect(screen.queryByLabelText('api.requests_per_minute')).toBeNull()
    expect(screen.getByText('Requests a minute').tagName).toBe('LABEL')
  })

  it('names the group by the label when the control is an element, which has no id to point a label at', () => {
    render(<SettingRow label="Model" control={<button type="button">Choose</button>} />)
    expect(screen.getByText('Model').tagName).toBe('SPAN')
    expect(screen.getByRole('group', { name: 'Model' })).toContainElement(screen.getByRole('button', { name: 'Choose' }))
  })

  it('takes a control as an element as well as a function', () => {
    render(<SettingRow label="Model" control={<button type="button">Choose</button>} />)
    expect(screen.getByRole('button', { name: 'Choose' })).toBeEnabled()
  })
})

describe('read-only', () => {
  it('draws the value as plain text and no control', () => {
    const { container } = renderRow(true, '120 a minute')
    expect(screen.getByTestId('setting-row-value')).toHaveTextContent('120 a minute')
    expect(container.querySelector('input, button, select, textarea')).toBeNull()
    expect(screen.queryByRole('textbox')).toBeNull()
    expect(screen.getByText('Requests a minute').tagName).not.toBe('LABEL')
  })

  it('reads "Not set" when there is no value', () => {
    renderRow(true)
    expect(screen.getByTestId('setting-row-value')).toHaveTextContent('Not set')
  })

  it('draws a switch row as its state in words, with no switch', () => {
    render(<SwitchRow label="Heartbeat" checked onSave={async () => undefined} readOnly />)
    expect(screen.queryByRole('switch')).toBeNull()
    expect(screen.getByTestId('setting-row-value')).toHaveTextContent('On')
  })
})
