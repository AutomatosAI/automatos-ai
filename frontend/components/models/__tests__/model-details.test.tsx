/**
 * PRD-287 D7 — a model's details: in the several-at-once form it ticks or unticks the model under the same
 * rule the list uses, and stops at the maximum.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ModelDetails } from '../model-details'
import { TICK_THIS_MODEL, UNTICK_THIS_MODEL } from '../model-copy'
import type { CatalogModel } from '../model-types'
import type { PickMode } from '../pick-mode'
import { NO_KEY, model } from './model-fixtures'

afterEach(cleanup)

const SONNET = model({ model_id: 'claude-sonnet', display_name: 'Claude Sonnet' })
const HAIKU = model({ model_id: 'claude-haiku', display_name: 'Claude Haiku' })

function many(selected: CatalogModel[], max: number | null, onToggle = vi.fn()): PickMode {
  return {
    kind: 'many', max, onToggle,
    selected: selected.map((entry) => ({ model_id: entry.model_id, provider: entry.serving_provider })),
  }
}

function details(entry: CatalogModel, mode: PickMode) {
  return render(<ModelDetails model={entry} mode={mode} permission="yes" onBack={vi.fn()} />)
}

describe('a model’s details in the several-at-once form', () => {
  it('ticks the model it shows', () => {
    const onToggle = vi.fn()
    details(SONNET, many([], null, onToggle))

    fireEvent.click(screen.getByRole('button', { name: TICK_THIS_MODEL }))
    expect(onToggle).toHaveBeenCalledWith(SONNET)
  })

  it('unticks a model already ticked, even at the maximum', () => {
    const onToggle = vi.fn()
    details(SONNET, many([SONNET], 1, onToggle))

    const button = screen.getByRole('button', { name: UNTICK_THIS_MODEL })
    expect(button).not.toBeDisabled()
    fireEvent.click(button)
    expect(onToggle).toHaveBeenCalledWith(SONNET)
  })

  it('cannot tick past the maximum', () => {
    details(HAIKU, many([SONNET], 1))

    expect(screen.getByRole('button', { name: TICK_THIS_MODEL })).toBeDisabled()
  })

  it('cannot tick a model that cannot be chosen', () => {
    details(model({ model_id: 'claude-old', choosable: false, not_choosable_reason: NO_KEY }), many([], null))

    expect(screen.getByRole('button', { name: TICK_THIS_MODEL })).toBeDisabled()
  })

  it('draws no tick button when the list is only read', () => {
    details(SONNET, { kind: 'read' })

    expect(screen.queryByRole('button', { name: TICK_THIS_MODEL })).toBeNull()
  })
})
