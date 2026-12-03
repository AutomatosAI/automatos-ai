/**
 * PRD-287 US-408 (D15) — a lean agent's allowed models get a screen: under the runtime profile on the
 * Model tab of its configuration modal, the list (`configuration.model_allow_list`) with the several-at-once
 * form.
 *
 * Drawn only while the profile is Lean. The list rides the form, so the modal's existing save sends
 * `configuration.model_allow_list` (through `PUT /api/agents/{id}`) only when the person changed it. The
 * several-at-once form is a stand-in here (it has its own tests in components/models): it adds one model.
 */
import { useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'

const AGENT_ID = 7

type Detail = Record<string, unknown>

function apiMock(saved: Detail) {
  return vi.fn(async (path: string) => {
    if (path === '/api/v1/memory/profiles') return { profiles: [], enabled: true }
    if (path === `/api/agents/${AGENT_ID}`) return saved
    throw new Error(`unexpected path ${path}`)
  })
}

async function load(request: ReturnType<typeof apiMock>) {
  vi.resetModules()
  vi.doMock('@/lib/auth-edition', () => ({ authEdition: 'saas', isLocal: false, isSaaS: true }))
  vi.doMock('@/lib/api-client', () => ({ apiClient: { request } }))
  vi.doMock('@/components/models/model-multi-picker', () => ({
    ModelMultiPicker: ({ label, value, onChange }: {
      label: string
      value: { model_id: string; provider: string }[]
      onChange: (routes: { model_id: string; provider: string }[]) => void
    }) => (
      <button type="button" data-testid="multi-picker" onClick={() => onChange([...value, { model_id: 'gpt-x', provider: 'openrouter' }])}>
        {label}
      </button>
    ),
  }))
  const runtime = await import('../runtime-section')
  const { ConfiguredAgentContext } = await import('../configured-agent-context')
  return { ...runtime, ConfiguredAgentContext }
}

afterEach(() => {
  vi.doUnmock('@/lib/auth-edition')
  vi.doUnmock('@/lib/api-client')
  vi.doUnmock('@/components/models/model-multi-picker')
  vi.resetModules()
  vi.restoreAllMocks()
})

type Loaded = Awaited<ReturnType<typeof load>>

/** The modal's wiring in miniature (as in runtime-profile.test.tsx): what handleSave spreads into `configuration`. */
function renderForm(mod: Loaded, configuration: Detail) {
  const onSave = vi.fn()
  function Form() {
    const [form, setForm] = useState<Detail>(() => ({ ...mod.runtimeFieldsFromConfiguration(configuration) }))
    return (
      <mod.ConfiguredAgentContext.Provider value={AGENT_ID}>
        <mod.RuntimeSection
          value={mod.normalizeRuntimeFields(form)}
          onChange={(field, value) => setForm((prev) => ({ ...prev, [field]: value }))}
        />
        <button type="button" onClick={() => onSave(mod.runtimeConfiguration(mod.normalizeRuntimeFields(form)))}>
          save
        </button>
      </mod.ConfiguredAgentContext.Provider>
    )
  }
  render(<Form />)
  return onSave
}

function save(onSave: ReturnType<typeof renderForm>) {
  fireEvent.click(screen.getByRole('button', { name: 'save' }))
  return onSave.mock.calls[onSave.mock.calls.length - 1][0]
}

const LEAN = { runtime: 'api', runtime_profile: 'lean', model_allow_list: [{ provider: 'anthropic', model_id: 'claude-a' }] }

describe('a lean agent’s allowed models', () => {
  it('shows the saved list, and an untouched agent saves no list', async () => {
    const mod = await load(apiMock({ configuration: LEAN }))
    const onSave = renderForm(mod, LEAN)
    expect(await screen.findByTestId('allowed-models-list')).toHaveTextContent('claude-a on anthropic')
    expect(save(onSave)).not.toHaveProperty('model_allow_list')
  })

  it('saves the list chosen in the several-at-once form, through the agent save', async () => {
    const mod = await load(apiMock({ configuration: LEAN }))
    const onSave = renderForm(mod, LEAN)
    fireEvent.click(await screen.findByRole('button', { name: 'Choose models' }))
    fireEvent.click(await screen.findByTestId('multi-picker'))
    expect(save(onSave).model_allow_list).toEqual([
      { provider: 'anthropic', model_id: 'claude-a' },
      { provider: 'openrouter', model_id: 'gpt-x' },
    ])
  })

  it('is not drawn for a Full agent, and appears, empty, once Lean is picked', async () => {
    const full = { runtime: 'api' }
    const mod = await load(apiMock({ configuration: full }))
    renderForm(mod, full)
    await waitFor(() => expect(screen.getByRole('radio', { name: 'Full' })).toBeChecked())
    expect(screen.queryByTestId('lean-model-allow-list')).toBeNull()
    fireEvent.click(screen.getByRole('radio', { name: 'Lean' }))
    expect(await screen.findByTestId('allowed-models-empty')).toBeInTheDocument()
  })

  it('is not drawn for a system agent', async () => {
    const mod = await load(apiMock({ is_system_agent: true, configuration: LEAN }))
    renderForm(mod, LEAN)
    expect(await screen.findByText('A system agent always runs Full.')).toBeInTheDocument()
    expect(screen.queryByTestId('lean-model-allow-list')).toBeNull()
  })
})
