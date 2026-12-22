/**
 * PRD-293 §4.6, D24 — where a value comes from, one chip per row: "Default" (resting), "Set here" (a warning
 * tint, with Reset) and "Set by the environment" (an info tint, no Reset: the row stays editable). Only Set here
 * offers Reset, and only when the row gives one.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ValueSource } from '../parts-copy'
import { SettingRow } from '../setting-row'
import { SourceChip } from '../source-chip'

afterEach(() => {
  cleanup()
})

const SOURCES: ReadonlyArray<[ValueSource, string, string]> = [
  ['default', 'Default', 'resting'],
  ['set_here', 'Set here', 'warning'],
  ['environment', 'Set by the environment', 'info'],
]
const WITHOUT_RESET: readonly ValueSource[] = ['default', 'environment']

describe('source chips', () => {
  it.each(SOURCES)('%s reads "%s" on a %s chip', (source, words, tone) => {
    render(<SourceChip source={source} label="Requests a minute" />)
    const chip = screen.getByTestId(`source-chip-${source}`)
    expect(chip).toHaveTextContent(words)
    expect(chip).toHaveAttribute('data-tone', tone)
  })

  it('Set here offers Reset for that row', () => {
    const onReset = vi.fn()
    render(<SourceChip source="set_here" label="Daily spend limit" onReset={onReset} />)
    fireEvent.click(screen.getByRole('button', { name: 'Reset Daily spend limit' }))
    expect(onReset).toHaveBeenCalledTimes(1)
  })

  it.each(WITHOUT_RESET)('%s offers no Reset', (source) => {
    render(<SourceChip source={source} label="Requests a minute" onReset={vi.fn()} />)
    expect(screen.queryByRole('button')).toBeNull()
  })

  it('a row set by the environment stays editable', () => {
    render(
      <SettingRow
        label="Requests a minute"
        marks={<SourceChip source="environment" label="Requests a minute" />}
        control={(ids) => <input id={ids.controlId} defaultValue="120" />}
      />,
    )
    expect(screen.getByLabelText('Requests a minute')).toBeEnabled()
    expect(screen.getByText('Set by the environment')).toBeInTheDocument()
  })
})
