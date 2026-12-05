/**
 * PRD-293 US-117 (D18): Auto's settings and the two model tier cards draw no Top P, Frequency Penalty or
 * Presence Penalty, and save none of them. Auto's requests use the provider's own defaults for the three.
 * A tier card handed the rows anyway (a server that still returns them) draws and saves none of them.
 */
import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, renderHook, screen } from '@testing-library/react'
import { Cog } from 'lucide-react'

const api = vi.hoisted(() => ({ get: vi.fn(), request: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/components/models/model-field', async () => ({ ModelField: (await import('./model-field-stub')).ModelFieldStub }))

import LLMTierCard from '../LLMTierCard'
import { OrchestratorLLMSection } from '../orchestrator-llm-section'
import { fallbackOrchestratorConfig } from '../orchestrator-settings-config'
import type { OrchestratorConfig } from '../orchestrator-settings-config'
import { useLLMSave } from '../use-orchestrator-settings'
import { UNLOCKED_MODEL_POLICY } from '@/lib/api/model-policy'
import type { SystemSetting } from '@/lib/api/system-settings'
import { resetModelPolicyCache } from '@/hooks/use-model-policy'

const ROUTE = { provider: 'openrouter', model_id: 'anthropic/claude-sonnet-5.5' }
const SAMPLING_KEYS = ['top_p', 'frequency_penalty', 'presence_penalty']
const SAMPLING_LABELS = [/Top P/i, /Frequency Penalty/i, /Presence Penalty/i]

function config(): OrchestratorConfig {
  return { ...fallbackOrchestratorConfig(), llm: { ...ROUTE, temperature: 0.7, max_tokens: 4000 } }
}

function row(key: string, value: string, id: number): SystemSetting {
  return {
    id, category: 'system_llm', key, value, value_type: 'number', description: null, is_sensitive: false,
    is_required: false, default_value: value, validation_rules: null, created_at: '2026-12-01T00:00:00Z',
    updated_at: '2026-12-01T00:00:00Z', created_by: 'system',
  }
}

const TIER_ROWS: SystemSetting[] = [
  { ...row('provider', 'openrouter', 1), value_type: 'string' },
  { ...row('model', 'google/gemini-2.5-flash', 2), value_type: 'string' },
  row('temperature', '0.3', 3),
  row('max_tokens', '8000', 4),
  row('top_p', '0.9', 5),
  row('frequency_penalty', '0.5', 6),
  row('presence_penalty', '0.2', 7),
]

beforeEach(() => {
  api.get.mockReset()
  api.request.mockReset()
  api.get.mockRejectedValue(new Error('404'))
  resetModelPolicyCache()
})

afterEach(cleanup)

describe("Auto's LLM section", () => {
  it('draws no Top P, no penalty and no advanced block for them', () => {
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
    for (const label of SAMPLING_LABELS) expect(screen.queryByText(label)).toBeNull()
    expect(screen.queryByRole('button', { name: /Advanced Performance Settings/ })).toBeNull()
    expect(screen.getByText(/Temperature/)).toBeInTheDocument()
  })

  it('starts from a block with none of the three when the config could not be read', () => {
    const keys = Object.keys(fallbackOrchestratorConfig().llm ?? {})
    expect(keys).toContain('temperature')
    for (const key of SAMPLING_KEYS) expect(keys).not.toContain(key)
  })

  it('sends none of the three when reset to the default', async () => {
    api.get.mockResolvedValue(ROUTE)
    api.request.mockResolvedValue({})
    const { result } = renderHook(() => useLLMSave(config(), vi.fn()))

    await act(async () => {
      await result.current.handleReset()
    })

    const put = api.request.mock.calls.find(([, init]) => init?.method === 'PUT')
    const sent = JSON.parse(put![1].body).llm
    expect(sent).toMatchObject({ ...ROUTE, max_tokens: 4000 })
    for (const key of SAMPLING_KEYS) expect(Object.keys(sent)).not.toContain(key)
  })
})

describe('The System LLM tier card', () => {
  it('draws none of the three, even when the server still returns their rows, and saves none of them', () => {
    const onSave = vi.fn()
    render(
      <LLMTierCard
        category="system_llm"
        title="System LLM"
        description="Background workers"
        icon={Cog}
        settings={TIER_ROWS}
        onSave={onSave}
        onReset={vi.fn()}
        saving={false}
        modelPolicy={UNLOCKED_MODEL_POLICY}
      />,
    )

    for (const key of SAMPLING_KEYS) expect(document.getElementById(`system_llm_${key}`)).toBeNull()
    expect(screen.queryByRole('button', { name: /Advanced Settings/ })).toBeNull()
    expect(document.getElementById('system_llm_temperature')).not.toBeNull()

    fireEvent.click(screen.getByRole('button', { name: /^save$/i }))
    const saved = onSave.mock.calls[0][0]
    expect(saved).toMatchObject({ temperature: '0.3', max_tokens: '8000' })
    for (const key of SAMPLING_KEYS) expect(Object.keys(saved)).not.toContain(key)
  })
})
