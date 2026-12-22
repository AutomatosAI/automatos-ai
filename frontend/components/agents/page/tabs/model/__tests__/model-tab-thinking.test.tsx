/**
 * PRD-293 D26 as the owner amended it on 18 Dec 2026 — an API agent's own thinking level on the Model tab: the
 * control Settings → Auto uses, open only when the catalogue says the model takes a level, locked at Off with its
 * sentence otherwise (Retry when the read failed), text for a viewer, and absent for a session agent. A pick goes
 * to the page's settings form as `thinking_level`.
 */
import { cleanup, fireEvent, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  THINKING_READ_FAILED, THINKING_UNSUPPORTED,
} from '@/components/settings/orchestrator-settings-config'
import { loadModelTab, renderModelTab, unloadModelTab } from './model-tab-stand-in'

const API_AGENT = { runtime: 'api', thinking_level: 'low' }
const CLI_AGENT = { runtime: 'cli', provider: 'claude', working_directory: '/w' }
const OWN_MODEL = { provider: 'own_server', model_id: 'thinker-1', temperature: 0.7, max_tokens: 4000 }

function apiMock() {
  return vi.fn(async (path: string) => {
    if (path === '/api/v1/cli-hosts/health') return { registry: [], providers_online: [] }
    if (path === '/api/v1/cli-hosts/settings') return { session_tools: [] }
    if (path === '/api/v1/memory/profiles') return { profiles: [], enabled: true }
    if (path.startsWith('/api/agents/7')) return { configuration: API_AGENT }
    throw new Error(`unexpected path ${path}`)
  })
}

const field = () => screen.getByTestId('model-thinking-level')
const level = (name: string) => within(field()).getByRole('radio', { name })

afterEach(() => {
  cleanup()
  unloadModelTab()
  vi.restoreAllMocks()
})

describe("an API agent's thinking level", () => {
  it('shows the stored level when the model takes one, and a pick goes to the form', async () => {
    const loaded = await loadModelTab(apiMock())
    const page = renderModelTab(loaded, { configuration: API_AGENT, modelConfig: OWN_MODEL, thinkingSupport: 'supported' })
    expect(within(field()).getByRole('radiogroup', { name: 'Thinking' })).toBeInTheDocument()
    expect(level('Low')).toHaveAttribute('aria-checked', 'true')
    expect(field()).not.toHaveAttribute('data-locked')
    fireEvent.click(level('High'))
    expect(page.setField).toHaveBeenCalledWith('thinking_level', 'high')
    expect(level('High')).toHaveAttribute('aria-checked', 'true')
    expect(page.setModelConfig).not.toHaveBeenCalled()
  })

  it('is locked at Off with its sentence when the model takes no level', async () => {
    const loaded = await loadModelTab(apiMock())
    const page = renderModelTab(loaded, { configuration: API_AGENT, modelConfig: OWN_MODEL, thinkingSupport: 'unsupported' })
    expect(field()).toHaveAttribute('data-locked', 'true')
    expect(field()).toHaveTextContent(THINKING_UNSUPPORTED)
    expect(level('Off')).toHaveAttribute('aria-checked', 'true')
    expect(level('High')).toBeDisabled()
    fireEvent.click(level('High'))
    expect(page.setField).not.toHaveBeenCalled()
  })

  it('offers Retry when the catalogue could not be read', async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, { configuration: API_AGENT, modelConfig: OWN_MODEL, thinkingSupport: 'failed' })
    expect(field()).toHaveTextContent(THINKING_READ_FAILED)
    fireEvent.click(within(field()).getByRole('button', { name: 'Retry' }))
    expect(loaded.stand.thinking.retry).toHaveBeenCalled()
  })

  it('reads as text for a viewer', async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, { configuration: API_AGENT, modelConfig: OWN_MODEL, thinkingSupport: 'supported', canEdit: false })
    expect(field()).toHaveTextContent('Low')
    expect(screen.queryAllByRole('radio')).toHaveLength(0)
  })

  it('is not drawn for a session agent', async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, { configuration: CLI_AGENT, modelConfig: OWN_MODEL, thinkingSupport: 'supported' })
    expect(screen.queryByTestId('model-thinking-level')).not.toBeInTheDocument()
  })
})
