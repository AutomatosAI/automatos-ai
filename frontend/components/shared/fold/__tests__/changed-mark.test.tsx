/**
 * PRD-293 §4.5 — a changed row: a "Changed" chip (the warning token as a tint, the word in normal text) and a
 * Reset link for that row, named for it. A reader's view has the chip and no Reset.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ChangedMark } from '../chips'
import { SettingRow } from '@/components/settings/parts/setting-row'

afterEach(() => {
  cleanup()
})

describe('Changed, with Reset', () => {
  it('shows "Changed" as a warning tint and resets that row', () => {
    const onReset = vi.fn()
    render(
      <SettingRow
        label="Temperature"
        help="The default is 0.7."
        marks={<ChangedMark label="Temperature" onReset={onReset} />}
        control={(ids) => <input id={ids.controlId} defaultValue="0.4" />}
      />,
    )
    const chip = screen.getByTestId('changed-chip')
    expect(chip).toHaveTextContent('Changed')
    expect(chip).toHaveAttribute('data-tone', 'warning')
    expect(chip.className).not.toMatch(/text-warning/)
    const reset = screen.getByRole('button', { name: 'Reset Temperature' })
    expect(reset).toHaveTextContent('Reset')
    fireEvent.click(reset)
    expect(onReset).toHaveBeenCalledTimes(1)
  })

  it('has no Reset when the row has none to give (a reader)', () => {
    render(<ChangedMark label="Temperature" />)
    expect(screen.getByText('Changed')).toBeInTheDocument()
    expect(screen.queryByRole('button')).toBeNull()
  })
})
