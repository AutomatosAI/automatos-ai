/**
 * PRD-287 US-303 — Auto's settings draw the closed field in place of the provider and model
 * dropdowns: it shows "follows the install's default" from the LLM block, a pick is saved as the
 * pair the field hands back through the same save (PUT /api/workspaces/current/orchestrator),
 * "Reset to this install's default" goes back to it, and there is no Local Model entry.
 */
import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'

const api = vi.hoisted(() => ({ get: vi.fn(), request: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/components/models/model-field', async () => ({ ModelField: (await import('./model-field-stub')).ModelFieldStub }))

import { AutoModelField, RESET_TO_INSTALL_DEFAULT } from '../auto-model-field'
import { OrchestratorLLMSection } from '../orchestrator-llm-section'
import { fallbackOrchestratorConfig } from '../orchestrator-settings-config'
import type { LLMConfig, OrchestratorConfig } from '../orchestrator-settings-config'
import { useLLMSave } from '../use-orchestrator-settings'
import { resetModelPolicyCache } from '@/hooks/use-model-policy'
import { PICK_BUTTON, stubPick } from './model-field-stub'

const ROUTE = '/api/workspaces/current/orchestrator'

function llm(over: Partial<LLMConfig> = {}): LLMConfig {
  return {
    provider: 'openrouter', model_id: 'anthropic/claude-sonnet-5.5', temperature: 0.7, max_tokens: 4000,
    top_p: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, stop: null, timeout: null, ...over,
  }
}

function config(block: LLMConfig): OrchestratorConfig {
  return { ...fallbackOrchestratorConfig(), llm: block }
}

beforeEach(() => {
  api.get.mockReset()
  api.request.mockReset()
  api.get.mockRejectedValue(new Error('404'))
  resetModelPolicyCache()
})

afterEach(cleanup)

describe("Auto's model field", () => {
  it('draws the field for Auto with the stored pair, and says when Auto follows the install default', () => {
    render(<AutoModelField llm={llm({ follows_install_default: true })} onLLMPatch={vi.fn()} onReset={vi.fn()} saving={false} />)

    const field = screen.getByTestId('model-field')
    expect(field).toHaveAttribute('data-purpose', 'auto')
    expect(field).toHaveAttribute('data-follows', 'true')
    expect(screen.getByTestId('model-field-value')).toHaveTextContent('anthropic/claude-sonnet-5.5|openrouter')
  })

  it('does not say so for a model the workspace chose', () => {
    render(<AutoModelField llm={llm({ follows_install_default: false })} onLLMPatch={vi.fn()} onReset={vi.fn()} saving={false} />)

    expect(screen.getByTestId('model-field')).toHaveAttribute('data-follows', 'false')
  })

  it('writes a pick as the pair, no longer following the default', () => {
    stubPick.current = { model_id: 'gpt-6.2-sol', provider: 'openai' }
    const onLLMPatch = vi.fn()
    render(<AutoModelField llm={llm({ follows_install_default: true })} onLLMPatch={onLLMPatch} onReset={vi.fn()} saving={false} />)

    fireEvent.click(screen.getByRole('button', { name: PICK_BUTTON }))

    expect(onLLMPatch).toHaveBeenCalledWith({ provider: 'openai', model_id: 'gpt-6.2-sol', follows_install_default: false })
  })

  it("offers Reset to this install's default", () => {
    const onReset = vi.fn()
    render(<AutoModelField llm={llm()} onLLMPatch={vi.fn()} onReset={onReset} saving={false} />)

    fireEvent.click(screen.getByRole('button', { name: RESET_TO_INSTALL_DEFAULT }))

    expect(onReset).toHaveBeenCalledTimes(1)
  })
})

describe("Auto's settings section", () => {
  it('draws the field in place of the provider and model dropdowns, with no Local Model entry', () => {
    render(
      <OrchestratorLLMSection
        orchConfig={config(llm())}
        formData={{}}
        saving={false}
        onLLMChange={vi.fn()}
        onLLMPatch={vi.fn()}
        onOrchChange={vi.fn()}
        onInputChange={vi.fn()}
        onSave={vi.fn()}
        onReset={vi.fn()}
      />,
    )

    expect(screen.getByTestId('model-field')).toHaveAttribute('data-purpose', 'auto')
    expect(screen.queryByText('Local Model')).toBeNull()
    expect(screen.queryByText('LLM Provider')).toBeNull()
    expect(screen.queryByText('LLM Model')).toBeNull()
    expect(screen.getByRole('button', { name: RESET_TO_INSTALL_DEFAULT })).toBeInTheDocument()
  })
})

describe("Auto's save", () => {
  it('saves the pair through the same route and takes the answer: Auto follows the default again', async () => {
    const saved = llm({ model_id: 'anthropic/claude-haiku-5-5', provider: 'anthropic', follows_install_default: true })
    api.request.mockResolvedValue({ status: 'saved', orchestrator: { llm: saved } })
    const start = config(llm({ model_id: 'anthropic/claude-haiku-5-5', provider: 'anthropic', follows_install_default: false }))
    const setOrchConfig = vi.fn()
    const { result } = renderHook(() => useLLMSave(start, setOrchConfig))

    await act(async () => {
      await result.current.handleSaveLLM()
    })

    const [route, init] = api.request.mock.calls[0]
    expect(route).toBe(ROUTE)
    expect(init.method).toBe('PUT')
    expect(JSON.parse(init.body).llm).toMatchObject({ provider: 'anthropic', model_id: 'anthropic/claude-haiku-5-5' })
    await waitFor(() => expect(setOrchConfig).toHaveBeenCalledWith({ ...start, llm: saved }))
  })
})
