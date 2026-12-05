/**
 * PRD-293 US-104 — Auto's settings draw no field that changes nothing: no retry attempts,
 * concurrent requests, cache TTL, stop sequences or request timeout. The save carries none of
 * the saved-and-never-sent keys, and the tab reads no install-wide system setting, so a person
 * who may not call that route sees no load error.
 */
import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'

const api = vi.hoisted(() => ({ get: vi.fn(), request: vi.fn() }))
const toastError = vi.hoisted(() => vi.fn())

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: toastError } }))
vi.mock('@/components/models/model-field', async () => ({ ModelField: (await import('./model-field-stub')).ModelFieldStub }))
vi.mock('../harness-settings-section', () => ({ HarnessSettingsSection: () => null }))
vi.mock('../orchestrator-heartbeat-section', () => ({ OrchestratorHeartbeatSection: () => null }))
vi.mock('../orchestrator-soul-section', () => ({ OrchestratorSoulSection: () => null }))

import SystemLLMSettingsTab from '../SystemLLMSettingsTab'
import { OrchestratorLLMSection } from '../orchestrator-llm-section'
import { fallbackOrchestratorConfig } from '../orchestrator-settings-config'
import type { LLMConfig, OrchestratorConfig } from '../orchestrator-settings-config'
import { useLLMSave } from '../use-orchestrator-settings'
import { resetModelPolicyCache } from '@/hooks/use-model-policy'

const ROUTE = '/api/workspaces/current/orchestrator'
const REMOVED_LABELS = [/Retry Attempts/, /Concurrent Requests/, /Cache TTL/, /Stop Sequences/, /Request Timeout/]
const KEPT_LABELS = [/Thinking Level/, /Temperature/, /Max Tokens/, /Top P/, /Frequency Penalty/, /Presence Penalty/]

function llm(): LLMConfig {
  return {
    provider: 'openrouter', model_id: 'anthropic/claude-sonnet-5.5', temperature: 0.7, max_tokens: 4000,
    top_p: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0,
  }
}

function config(): OrchestratorConfig {
  return { ...fallbackOrchestratorConfig(), llm: llm() }
}

beforeEach(() => {
  api.get.mockReset()
  api.request.mockReset()
  toastError.mockReset()
  api.get.mockRejectedValue(new Error('404'))
  resetModelPolicyCache()
})

afterEach(cleanup)

function drawSection() {
  render(
    <OrchestratorLLMSection
      orchConfig={config()}
      saving={false}
      onLLMChange={vi.fn()}
      onLLMPatch={vi.fn()}
      onOrchChange={vi.fn()}
      onSave={vi.fn()}
      onReset={vi.fn()}
    />,
  )
  fireEvent.click(screen.getByRole('button', { name: /Advanced Performance Settings/ }))
}

describe("Auto's LLM section", () => {
  it('draws none of the five fields that changed nothing', () => {
    drawSection()
    for (const label of REMOVED_LABELS) expect(screen.queryByText(label)).toBeNull()
  })

  it('still draws the model, temperature, max tokens, thinking level, Top P and the two penalties', () => {
    drawSection()
    expect(screen.getByTestId('model-field')).toBeInTheDocument()
    for (const label of KEPT_LABELS) expect(screen.getByText(label)).toBeInTheDocument()
  })
})

describe("Auto's LLM save", () => {
  it('carries no stop or timeout key', async () => {
    api.request.mockResolvedValue({ status: 'saved' })
    const { result } = renderHook(() => useLLMSave(config(), vi.fn()))

    await act(async () => {
      await result.current.handleSaveLLM()
    })

    const [route, init] = api.request.mock.calls[0]
    expect(route).toBe(ROUTE)
    const sent = JSON.parse(init.body).llm
    expect(sent).toMatchObject({ model_id: 'anthropic/claude-sonnet-5.5', temperature: 0.7 })
    expect(Object.keys(sent)).not.toContain('stop')
    expect(Object.keys(sent)).not.toContain('timeout')
  })

  it('carries no stop or timeout key when reset to the default', async () => {
    api.get.mockResolvedValue({ provider: 'openrouter', model_id: 'anthropic/claude-sonnet-5.5' })
    api.request.mockResolvedValue({})
    const { result } = renderHook(() => useLLMSave(config(), vi.fn()))

    await act(async () => {
      await result.current.handleReset()
    })

    const put = api.request.mock.calls.find(([, init]) => init?.method === 'PUT')
    const sent = JSON.parse(put![1].body).llm
    expect(Object.keys(sent)).not.toContain('stop')
    expect(Object.keys(sent)).not.toContain('timeout')
  })
})

describe('The Orchestrator tab for a person who may not read system settings', () => {
  it('reads no system setting and shows no load error', async () => {
    api.request.mockImplementation(async (route: string) => {
      if (route === ROUTE) return config()
      throw new Error('403')
    })

    render(<SystemLLMSettingsTab />)

    await waitFor(() => expect(screen.getByText('LLM Configuration')).toBeInTheDocument())
    await waitFor(() => expect(api.request).toHaveBeenCalledWith(ROUTE))
    expect(api.request.mock.calls.some(([route]) => String(route).includes('/api/system-settings'))).toBe(false)
    expect(toastError).not.toHaveBeenCalled()
  })
})
