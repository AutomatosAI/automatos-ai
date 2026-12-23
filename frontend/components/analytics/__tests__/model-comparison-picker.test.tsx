/**
 * PRD-287 US-303 — the cost comparison in Analytics chooses its models with the several-at-once
 * form, up to four, and asks the comparison for each chosen route as `model@provider`. The form
 * itself is tested in components/models/__tests__/model-multi-picker.test.tsx.
 *
 * PRD-315 6.6 — the form, which holds the whole catalogue, is in a dialog: the page has a button.
 */
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, renderHook, screen } from '@testing-library/react'

import type { ModelRoute } from '@/components/models/model-types'

interface PickerProps { value: ModelRoute[]; onChange: (routes: ModelRoute[]) => void }
const picker = vi.hoisted(() => ({ props: null as null | PickerProps }))

vi.mock('@/components/models/model-multi-picker', () => ({
  ModelMultiPicker: (props: PickerProps) => {
    picker.props = props
    return <div data-testid="model-multi-picker" />
  },
}))

import { COMPARISON_LABEL, COMPARISON_MAX, ModelComparisonPicker, comparisonKey, useComparedRoutes } from '../model-comparison-picker'

const ROUTES = [
  { model_id: 'anthropic/claude-sonnet-5.5', provider: 'openrouter' },
  { model_id: 'kimi-k3', provider: 'nvidia' },
]

const press = (name: string) => fireEvent.click(screen.getByRole('button', { name }))
/** Tick these in the open form. */
const tick = (routes: ModelRoute[]) => act(() => picker.props?.onChange(routes))

afterEach(() => {
  cleanup()
  picker.props = null
})

describe('the cost comparison picks with the several-at-once form', () => {
  it('draws no catalogue on the page: only the button that opens it', () => {
    render(<ModelComparisonPicker routes={[]} onChange={vi.fn()} />)
    expect(screen.getByRole('button', { name: 'Choose models' })).toBeInTheDocument()
    expect(screen.queryByTestId('model-multi-picker')).toBeNull()
  })

  it('opens the form for up to four models, with the chosen routes', () => {
    render(<ModelComparisonPicker routes={ROUTES} onChange={vi.fn()} />)
    press('Change models')

    expect(COMPARISON_MAX).toBe(4)
    expect(screen.getByRole('dialog', { name: COMPARISON_LABEL })).toBeInTheDocument()
    expect(picker.props).toMatchObject({ label: COMPARISON_LABEL, purpose: 'list', max: 4, value: ROUTES })
  })

  it('compares what was ticked once Compare is pressed, and not before', () => {
    const onChange = vi.fn()
    render(<ModelComparisonPicker routes={[]} onChange={onChange} />)
    press('Choose models')
    expect(screen.getByRole('button', { name: 'Compare' })).toBeDisabled()
    tick(ROUTES)
    expect(onChange).not.toHaveBeenCalled()
    press('Compare')
    expect(onChange).toHaveBeenCalledWith(ROUTES)
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('changes nothing on Cancel, and opens on the chosen routes again', () => {
    const onChange = vi.fn()
    render(<ModelComparisonPicker routes={ROUTES} onChange={onChange} />)
    press('Change models')
    tick([])
    expect(screen.getByRole('button', { name: 'Clear the comparison' })).toBeEnabled()
    press('Cancel')
    expect(onChange).not.toHaveBeenCalled()
    press('Change models')
    expect(picker.props?.value).toEqual(ROUTES)
  })

  it('asks the comparison for each chosen route as model@provider', () => {
    const { result } = renderHook(() => useComparedRoutes())
    expect(result.current.modelIds).toEqual([])

    act(() => result.current.setRoutes(ROUTES))

    expect(result.current.modelIds).toEqual(['anthropic/claude-sonnet-5.5@openrouter', 'kimi-k3@nvidia'])
    expect(comparisonKey(ROUTES[1])).toBe('kimi-k3@nvidia')
  })

  it('Analytics draws it in place of the dropdown of the added list', () => {
    const source = readFileSync(path.resolve(__dirname, '../costs/model-comparison.tsx'), 'utf8')

    expect(source).toContain('<ModelComparisonPicker routes={routes} onChange={setRoutes} />')
    expect(source).toContain('useModelComparison(modelIds, period)')
    expect(source).not.toContain('useWorkspaceModels')
    expect(source).not.toContain('Add Model')
  })
})
