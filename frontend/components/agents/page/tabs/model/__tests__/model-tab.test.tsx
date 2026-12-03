/**
 * PRD-291 §4.4, US-103, US-108, US-114 — the Model tab: its two shapes, D18 (a session agent shows no API
 * setting, and a change to a session and back keeps the stored values), D19 (the Runtime choice only while
 * session mode is on), a session agent where session mode is off, the profile fields under both shapes, and
 * a viewer. Every change goes to the page's settings form; the tab calls no route that writes.
 */
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { SESSION_AGENT_MODEL_LINE } from '@/components/agents/agent-model-field'
import { SESSION_MODE_OFF_LINE, SESSION_MODE_UNREAD_LINE } from '../model-copy'
import { loadModelTab, renderModelTab, unloadModelTab, type Detail } from './model-tab-stand-in'

const API_AGENT = { runtime: 'api' }
const CLI_AGENT = { runtime: 'cli', provider: 'claude', working_directory: '/w' }
const STORED_SETTINGS = { model_id: 'kimi-k3', provider: 'nvidia', temperature: 0.3, max_tokens: 4000, top_p: 0.9, frequency_penalty: 0.5, presence_penalty: 0.2 }

const ON = { on: true, failed: false }
const OFF = { on: false, failed: false }
const UNKNOWN = { on: null, failed: false }
const UNREAD = { on: false, failed: true }

/** apiClient.request by path; every call is recorded, so a test can say which reads were made. */
function apiMock(saved: Detail = { configuration: API_AGENT }) {
  return vi.fn(async (path: string) => {
    if (path === '/api/v1/cli-hosts/health') return { registry: [], providers_online: [] }
    if (path === '/api/v1/cli-hosts/settings') return { session_tools: [] }
    if (path.startsWith('/api/v1/cli-hosts/workspace-check')) throw new Error('no host')
    if (path === '/api/v1/memory/profiles') return { profiles: [], enabled: true }
    if (path.startsWith('/api/agents/7')) return saved
    throw new Error(`unexpected path ${path}`)
  })
}

const sessionReads = (request: ReturnType<typeof apiMock>) =>
  request.mock.calls.map(([path]) => String(path)).filter((path) => path.startsWith('/api/v1/cli-hosts'))
const slider = (name: string) => screen.getByRole('slider', { name }) as HTMLInputElement
const runtimeRadio = (name: 'API model' | 'Session on your machine') => screen.getByRole('radio', { name: new RegExp(name) })

afterEach(() => {
  cleanup()
  unloadModelTab()
  vi.restoreAllMocks()
})

describe('two shapes, chosen by Runtime', () => {
  it('an API agent: the choice with its note, the closed field and the five settings', async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, { configuration: API_AGENT, modelConfig: STORED_SETTINGS })
    expect(screen.getByRole('radiogroup', { name: 'Runtime' })).toBeInTheDocument()
    expect(screen.getByTestId('runtime-explainer')).toHaveTextContent('What the choice changes')
    expect(screen.getByTestId('model-field-value')).toHaveTextContent('kimi-k3')
    for (const name of ['Temperature', 'Max output tokens', 'Top P (nucleus sampling)', 'Frequency penalty', 'Presence penalty']) {
      expect(slider(name)).toBeInTheDocument()
    }
    expect(slider('Temperature').value).toBe('0.3')
    expect(screen.getByTestId('model-setting-temperature')).toHaveTextContent('0.30')
    expect(screen.queryByTestId('agent-model-session')).not.toBeInTheDocument()
    expect(screen.queryByLabelText(/Workspace folder/)).not.toBeInTheDocument()
  })

  it('a stored temperature of 0 reads 0, not the default', async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, { configuration: API_AGENT, modelConfig: { ...STORED_SETTINGS, temperature: 0 } })
    expect(slider('Temperature').value).toBe('0')
  })

  it('a session agent: the note, the line and the session fields, and no API setting (D18)', async () => {
    const loaded = await loadModelTab(apiMock({ configuration: CLI_AGENT }))
    renderModelTab(loaded, { configuration: CLI_AGENT, modelConfig: STORED_SETTINGS })
    expect(screen.getByTestId('runtime-explainer')).toBeInTheDocument()
    expect(screen.getByTestId('agent-model-session')).toHaveTextContent(SESSION_AGENT_MODEL_LINE)
    expect(screen.getByLabelText(/Workspace folder/)).toBeInTheDocument()
    expect(screen.queryByRole('slider')).not.toBeInTheDocument()
    expect(screen.queryByTestId('model-field')).not.toBeInTheDocument()
    expect(screen.queryByText(/do not apply to sessions/)).not.toBeInTheDocument()
  })

  it('a pick in the closed field and a slider go to setModelConfig', async () => {
    const loaded = await loadModelTab(apiMock())
    const page = renderModelTab(loaded, { configuration: API_AGENT, modelConfig: STORED_SETTINGS })
    fireEvent.click(screen.getByRole('button', { name: 'pick a model' }))
    fireEvent.change(slider('Presence penalty'), { target: { value: '1' } })
    expect(page.setModelConfig.mock.calls).toEqual([['model_id', 'picked-model'], ['provider', 'openrouter'], ['presence_penalty', 1]])
    expect(page.setRuntimeField).not.toHaveBeenCalled()
  })
})

describe('D18: the stored settings survive a session and come back', () => {
  it('API to session and back: the five values are untouched and drawn again, and Save sends them as stored', async () => {
    const loaded = await loadModelTab(apiMock())
    const page = renderModelTab(loaded, { configuration: API_AGENT, modelConfig: STORED_SETTINGS })
    fireEvent.click(runtimeRadio('Session on your machine'))
    expect(page.setRuntimeField).toHaveBeenLastCalledWith('runtime', 'cli')
    expect(screen.queryByRole('slider')).not.toBeInTheDocument()
    fireEvent.click(runtimeRadio('API model'))
    expect(page.setRuntimeField).toHaveBeenLastCalledWith('runtime', 'api')
    expect(slider('Temperature').value).toBe('0.3')
    expect(slider('Max output tokens').value).toBe('4000')
    expect(screen.getByTestId('model-setting-top_p')).toHaveTextContent('0.90')
    expect(page.setModelConfig).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'save' }))
    expect(page.onSave.mock.calls[0][0].model_config).toEqual(STORED_SETTINGS)
    expect(page.onSave.mock.calls[0][0].configuration).toEqual({ runtime: 'api' })
  })
})

describe('D19: the Runtime choice follows the server', () => {
  it('is drawn while session mode is on', async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, { configuration: API_AGENT, sessionMode: ON })
    expect(screen.getByRole('radiogroup', { name: 'Runtime' })).toBeInTheDocument()
  })

  it('is not drawn while it is off, and the API shape stands', async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, { configuration: API_AGENT, sessionMode: OFF })
    expect(screen.queryByTestId('runtime-section')).not.toBeInTheDocument()
    expect(screen.queryByTestId('runtime-explainer')).not.toBeInTheDocument()
    expect(screen.getByTestId('model-shape-api')).toBeInTheDocument()
  })

  it('is not drawn while not yet known, and a session agent shows its line only, with no session read', async () => {
    const request = apiMock({ configuration: CLI_AGENT })
    const loaded = await loadModelTab(request)
    renderModelTab(loaded, { configuration: CLI_AGENT, sessionMode: UNKNOWN })
    expect(screen.queryByTestId('runtime-section')).not.toBeInTheDocument()
    expect(screen.getByTestId('agent-model-session')).toBeInTheDocument()
    expect(screen.queryByTestId('model-shape-session')).not.toBeInTheDocument()
    expect(screen.queryByTestId('session-mode-off')).not.toBeInTheDocument()
    await waitFor(() => expect(request).toHaveBeenCalledWith('/api/v1/memory/profiles'))
    expect(sessionReads(request)).toEqual([])
  })
})

describe('a session agent where session mode is off', () => {
  it('shows the line, says so, draws no session field and makes no session read', async () => {
    const request = apiMock({ configuration: CLI_AGENT })
    const loaded = await loadModelTab(request)
    renderModelTab(loaded, { configuration: CLI_AGENT, modelConfig: STORED_SETTINGS, sessionMode: OFF })
    expect(screen.getByTestId('agent-model-session')).toHaveTextContent(SESSION_AGENT_MODEL_LINE)
    expect(screen.getByTestId('session-mode-off')).toHaveTextContent(SESSION_MODE_OFF_LINE)
    expect(screen.queryByLabelText(/Workspace folder/)).not.toBeInTheDocument()
    expect(screen.queryByLabelText('CLI')).not.toBeInTheDocument()
    expect(screen.queryByTestId('runtime-section')).not.toBeInTheDocument()
    await waitFor(() => expect(request).toHaveBeenCalledWith('/api/v1/memory/profiles'))
    expect(sessionReads(request)).toEqual([])
  })

  it('"Move to an API model" sets runtime api on the form, and the API shape is drawn, ready for Save', async () => {
    const loaded = await loadModelTab(apiMock({ configuration: CLI_AGENT }))
    const page = renderModelTab(loaded, { configuration: CLI_AGENT, modelConfig: STORED_SETTINGS, sessionMode: OFF })
    fireEvent.click(screen.getByRole('button', { name: 'Move to an API model' }))
    expect(page.setRuntimeField).toHaveBeenCalledWith('runtime', 'api')
    expect(screen.getByTestId('model-shape-api')).toBeInTheDocument()
    expect(slider('Temperature').value).toBe('0.3')
    fireEvent.click(screen.getByRole('button', { name: 'save' }))
    expect(page.onSave.mock.calls[0][0].configuration).toEqual({ runtime: 'api' })
  })

  it('a failed read is off, and says it could not check rather than that the mode is off', async () => {
    const loaded = await loadModelTab(apiMock({ configuration: CLI_AGENT }))
    renderModelTab(loaded, { configuration: CLI_AGENT, sessionMode: UNREAD })
    expect(screen.getByTestId('session-mode-off')).toHaveTextContent(SESSION_MODE_UNREAD_LINE)
    expect(screen.queryByText(SESSION_MODE_OFF_LINE)).not.toBeInTheDocument()
    expect(screen.queryByTestId('runtime-section')).not.toBeInTheDocument()
  })
})

describe('the profile fields, under both shapes', () => {
  it.each([
    ['an API agent', API_AGENT],
    ['a session agent', CLI_AGENT],
  ])('%s gets Runtime profile and Memory profile', async (_name, configuration) => {
    const loaded = await loadModelTab(apiMock({ configuration }))
    renderModelTab(loaded, { configuration })
    expect(screen.getByTestId('runtime-profile')).toBeInTheDocument()
    expect(screen.getByTestId('memory-profile')).toBeInTheDocument()
    await waitFor(() => expect(screen.getByRole('radio', { name: 'Full' })).toBeChecked())
  })

  it('a lean session agent also gets its allowed models', async () => {
    const configuration = { ...CLI_AGENT, runtime_profile: 'lean' }
    const loaded = await loadModelTab(apiMock({ configuration }))
    renderModelTab(loaded, { configuration })
    expect(await screen.findByTestId('lean-model-allow-list')).toBeInTheDocument()
  })
})

describe('a viewer (US-108)', () => {
  it('reads an API agent as text: the runtime, a locked model field, the five values, the profiles', async () => {
    const loaded = await loadModelTab(apiMock())
    const page = renderModelTab(loaded, { configuration: API_AGENT, modelConfig: STORED_SETTINGS, canEdit: false })
    expect(screen.getByTestId('runtime-read-only')).toHaveTextContent('API model')
    expect(screen.getByTestId('model-field')).toHaveAttribute('data-disabled', 'true')
    expect(screen.queryByRole('button', { name: 'pick a model' })).not.toBeInTheDocument()
    expect(screen.getByTestId('model-setting-temperature')).toHaveTextContent('0.30')
    expect(screen.getByTestId('model-setting-max_tokens')).toHaveTextContent('4000')
    expect(await screen.findByTestId('runtime-profile-read-only')).toHaveTextContent('Full')
    expect(screen.getByTestId('memory-profile-read-only')).toBeInTheDocument()
    expect(screen.queryAllByRole('radio')).toHaveLength(0)
    expect(screen.queryAllByRole('slider')).toHaveLength(0)
    expect(screen.queryAllByRole('textbox')).toHaveLength(0)
    expect(page.setRuntimeField).not.toHaveBeenCalled()
    expect(page.setModelConfig).not.toHaveBeenCalled()
  })

  it('reads a session agent as text: CLI, model, folder, worktree On or Off, permission mode', async () => {
    const configuration = { ...CLI_AGENT, model: 'fable', worktree_per_ticket: false }
    const loaded = await loadModelTab(apiMock({ configuration }))
    const page = renderModelTab(loaded, { configuration, canEdit: false })
    expect(screen.getByTestId('runtime-read-only')).toHaveTextContent('Session on your machine')
    expect(screen.getByTestId('cli-provider-read-only')).toHaveTextContent('claude')
    expect(screen.getByTestId('cli-model-read-only')).toHaveTextContent('fable')
    expect(screen.getByTestId('cli-worktree-read-only')).toHaveTextContent('Off')
    expect(screen.getByText('/w')).toBeInTheDocument()
    expect(screen.queryAllByRole('textbox')).toHaveLength(0)
    expect(screen.queryAllByRole('checkbox')).toHaveLength(0)
    expect(screen.queryAllByRole('combobox')).toHaveLength(0)
    expect(page.setRuntimeField).not.toHaveBeenCalled()
  })

  it('a stored session agent where session mode is off: the lines, and no button', async () => {
    const loaded = await loadModelTab(apiMock({ configuration: CLI_AGENT }))
    renderModelTab(loaded, { configuration: CLI_AGENT, sessionMode: OFF, canEdit: false })
    expect(screen.getByTestId('session-mode-off')).toHaveTextContent(SESSION_MODE_OFF_LINE)
    expect(screen.queryByRole('button', { name: 'Move to an API model' })).not.toBeInTheDocument()
  })
})
