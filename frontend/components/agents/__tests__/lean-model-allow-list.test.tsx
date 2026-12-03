/**
 * PRD-287 US-408 (D15) — a lean agent's allowed models get a screen: under the runtime profile on the
 * agent page's Model tab, the list (`configuration.model_allow_list`) with the several-at-once form.
 *
 * Drawn only while the profile is Lean. The list rides the page's settings form, so the page's Save sends
 * `configuration.model_allow_list` (through `PUT /api/agents/{id}`) only when the person changed it. The
 * several-at-once form is a stand-in here (it has its own tests in components/models): it adds one model.
 *
 * PRD-290: moved from the configuration popup's wiring to the page's (`model-tab-stand-in.tsx`).
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'

import {
  loadModelTab, renderModelTab, unloadModelTab, lastSavedConfiguration, DEFAULT_AGENT_ID, type LoadedModelTab, type RenderedModelTab,
} from '@/components/agents/page/tabs/model/__tests__/model-tab-stand-in'

const AGENT_ID = DEFAULT_AGENT_ID

type Detail = Record<string, unknown>

function apiMock(saved: Detail) {
  return vi.fn(async (path: string) => {
    if (path === '/api/v1/memory/profiles') return { profiles: [], enabled: true }
    if (path === `/api/agents/${AGENT_ID}`) return saved
    throw new Error(`unexpected path ${path}`)
  })
}

async function load(request: ReturnType<typeof apiMock>) {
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
  return loadModelTab(request)
}

afterEach(() => {
  cleanup()
  vi.doUnmock('@/components/models/model-multi-picker')
  unloadModelTab()
  vi.restoreAllMocks()
})

/** Session mode is off, as on a hosted install: the Runtime choice is not drawn. */
const HOSTED = { on: false, failed: false }

/** The Model tab of the saved agent, on the page's settings form (see model-tab-stand-in.tsx). */
function renderForm(mod: LoadedModelTab, configuration: Detail) {
  return renderModelTab(mod, { configuration, sessionMode: HOSTED })
}

function save(page: RenderedModelTab) {
  fireEvent.click(screen.getByRole('button', { name: 'save' }))
  return lastSavedConfiguration(page)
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

  it('a viewer (PRD-290 US-108) reads the list and has nothing to open', async () => {
    const mod = await load(apiMock({ configuration: LEAN }))
    renderModelTab(mod, { configuration: LEAN, sessionMode: HOSTED, canEdit: false })
    expect(await screen.findByTestId('allowed-models-list')).toHaveTextContent('claude-a on anthropic')
    expect(screen.queryByRole('button', { name: 'Choose models' })).not.toBeInTheDocument()
  })
})
