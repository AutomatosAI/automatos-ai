/**
 * PRD-287 US-303 — the agent screens' model part: the closed field with the stored pair, a pick
 * handed to the screen's own setter as the pair, and, for a session agent, one line and no field.
 * The field itself is tested in components/models/__tests__/model-field.test.tsx; here it is a
 * stand-in that shows what it was given and picks one model.
 */
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'

vi.mock('@/lib/llm-defaults', () => ({
  LLM_DEFAULTS: { model_id: 'install-default-model', provider: 'openrouter' },
}))
vi.mock('@/components/models/model-field', () => ({
  ModelField: (props: {
    label: string
    purpose: string
    value: { model_id?: string | null; provider?: string | null }
    onChange: (modelId: string, servingProvider: string) => void
    disabled?: boolean
  }) => (
    <div data-testid="model-field" data-purpose={props.purpose} data-label={props.label} data-disabled={String(Boolean(props.disabled))}>
      <span data-testid="model-field-value">{`${props.value.model_id}|${props.value.provider}`}</span>
      <button type="button" onClick={() => props.onChange('anthropic/claude-sonnet-5.5', 'openrouter')}>pick</button>
    </div>
  ),
}))

import { AGENT_MODEL_LABEL, AgentModelField, SESSION_AGENT_MODEL_LINE, agentModelValue } from '../agent-model-field'

afterEach(cleanup)

describe('the agent screens draw the closed field (PRD-287 US-303)', () => {
  it('draws the field for an agent, with the stored pair', () => {
    render(<AgentModelField config={{ model_id: 'kimi-k3', provider: 'nvidia' }} sessionAgent={false} onFieldChange={vi.fn()} />)

    const field = screen.getByTestId('model-field')
    expect(field).toHaveAttribute('data-purpose', 'agent')
    expect(field).toHaveAttribute('data-label', AGENT_MODEL_LABEL)
    expect(screen.getByTestId('model-field-value')).toHaveTextContent('kimi-k3|nvidia')
    expect(screen.queryByTestId('agent-model-session')).toBeNull()
  })

  it('hands the screen the pair the field picks, model then serving provider', () => {
    const onFieldChange = vi.fn()
    render(<AgentModelField config={{ model_id: 'kimi-k3', provider: 'nvidia' }} sessionAgent={false} onFieldChange={onFieldChange} />)

    fireEvent.click(screen.getByRole('button', { name: 'pick' }))

    expect(onFieldChange.mock.calls).toEqual([
      ['model_id', 'anthropic/claude-sonnet-5.5'],
      ['provider', 'openrouter'],
    ])
  })

  it('shows the install default while the agent names no model yet', () => {
    expect(agentModelValue(undefined)).toEqual({ model_id: 'install-default-model', provider: 'openrouter' })
    expect(agentModelValue({ model_id: '', provider: 'nvidia' })).toEqual({ model_id: 'install-default-model', provider: 'openrouter' })
    expect(agentModelValue({ model_id: 'kimi-k3' })).toEqual({ model_id: 'kimi-k3', provider: null })
  })

  it('a session agent shows the one line and no field', () => {
    render(<AgentModelField config={{ model_id: 'kimi-k3', provider: 'nvidia' }} sessionAgent onFieldChange={vi.fn()} />)

    expect(screen.getByTestId('agent-model-session')).toHaveTextContent(SESSION_AGENT_MODEL_LINE)
    expect(SESSION_AGENT_MODEL_LINE).toBe('This agent runs as a session on your machine. Its model is set there.')
    expect(screen.queryByTestId('model-field')).toBeNull()
  })

  it('PRD-290 US-108: a viewer gets the field locked, so its popup does not open', () => {
    const { rerender } = render(<AgentModelField config={{ model_id: 'kimi-k3', provider: 'nvidia' }} sessionAgent={false} onFieldChange={vi.fn()} />)
    expect(screen.getByTestId('model-field')).toHaveAttribute('data-disabled', 'false')
    rerender(<AgentModelField config={{ model_id: 'kimi-k3', provider: 'nvidia' }} sessionAgent={false} onFieldChange={vi.fn()} readOnly />)
    expect(screen.getByTestId('model-field')).toHaveAttribute('data-disabled', 'true')
    expect(screen.getByTestId('model-field-value')).toHaveTextContent('kimi-k3|nvidia')
  })
})
