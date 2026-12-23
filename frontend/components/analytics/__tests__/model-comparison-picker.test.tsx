/**
 * PRD-287 US-303 — the cost comparison in Analytics chooses its models with the several-at-once
 * form, up to four, and asks the comparison for each chosen route as `model@provider`. The form
 * itself is tested in components/models/__tests__/model-multi-picker.test.tsx.
 */
import React from 'react'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, render, renderHook } from '@testing-library/react'

const picker = vi.hoisted(() => ({ props: null as null | Record<string, unknown> }))

vi.mock('@/components/models/model-multi-picker', () => ({
  ModelMultiPicker: (props: Record<string, unknown>) => {
    picker.props = props
    return <div data-testid="model-multi-picker" />
  },
}))

import { COMPARISON_LABEL, COMPARISON_MAX, ModelComparisonPicker, comparisonKey, useComparedRoutes } from '../model-comparison-picker'

const ROUTES = [
  { model_id: 'anthropic/claude-sonnet-5.5', provider: 'openrouter' },
  { model_id: 'kimi-k3', provider: 'nvidia' },
]

afterEach(cleanup)

describe('the cost comparison picks with the several-at-once form', () => {
  it('draws the form for up to four models, with the chosen routes', () => {
    const onChange = vi.fn()
    render(<ModelComparisonPicker routes={ROUTES} onChange={onChange} />)

    expect(COMPARISON_MAX).toBe(4)
    expect(picker.props).toMatchObject({ label: COMPARISON_LABEL, purpose: 'list', max: 4, value: ROUTES, onChange })
  })

  it('asks the comparison for each chosen route as model@provider', () => {
    const { result } = renderHook(() => useComparedRoutes())
    expect(result.current.modelIds).toEqual([])

    act(() => result.current.setRoutes(ROUTES))

    expect(result.current.modelIds).toEqual(['anthropic/claude-sonnet-5.5@openrouter', 'kimi-k3@nvidia'])
    expect(comparisonKey(ROUTES[1])).toBe('kimi-k3@nvidia')
  })

  it('Analytics draws it in place of the dropdown of the added list', () => {
    const source = readFileSync(path.resolve(__dirname, '../analytics-costs.tsx'), 'utf8')

    expect(source).toContain('<ModelComparisonPicker routes={comparedRoutes} onChange={setComparedRoutes} />')
    expect(source).toContain('useModelComparison(selectedModelIds, comparisonPeriod)')
    expect(source).not.toContain('useWorkspaceModels')
    expect(source).not.toContain('Add Model')
  })
})
