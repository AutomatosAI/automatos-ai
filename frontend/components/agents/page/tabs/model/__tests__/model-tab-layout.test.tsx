/**
 * PRD-291 §4.9a, US-403 — the Model tab laid out from its own width. Main: where it runs, the model, the
 * profile. Side: an API agent's five sliders, or a session agent's tools. The two notices draw no side. Both
 * columns write the one settings form, and one Save sends it. No viewport breakpoint class arranges anything
 * inside the tab, the Runtime choice included.
 */
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { READABLE_CLASS } from '../../../tab-layout'
import { modelTabSide } from '../model-tab-model'
import { RuntimeChoice } from '../runtime-choice'
import { loadModelTab, renderModelTab, unloadModelTab, type Detail } from './model-tab-stand-in'

const API_AGENT = { runtime: 'api' }
const CLI_AGENT = { runtime: 'cli', provider: 'claude', working_directory: '/w' }
const STORED_SETTINGS = { model_id: 'kimi-k3', provider: 'nvidia', temperature: 0.3, max_tokens: 4000, top_p: 0.9, frequency_penalty: 0.5, presence_penalty: 0.2 }
const SLIDERS = ['Temperature', 'Max output tokens', 'Top P (nucleus sampling)', 'Frequency penalty', 'Presence penalty']
const SETTING_IDS = ['temperature', 'max_tokens', 'top_p', 'frequency_penalty', 'presence_penalty']

const ON = { on: true, failed: false }
const OFF = { on: false, failed: false }
const UNKNOWN = { on: null, failed: false }

/** A viewport breakpoint prefix on any class: `sm:`, `md:`, `lg:`, `xl:` or `2xl:`. */
const BREAKPOINT_CLASS = /(^|\s)(sm|md|lg|xl|2xl):/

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

const main = () => screen.getByTestId('tab-main')
const side = () => screen.getByTestId('tab-side')

function classesWithBreakpoints(root: Element): string[] {
  return Array.from(root.querySelectorAll('[class]'))
    .map((element) => element.getAttribute('class') ?? '')
    .filter((names) => BREAKPOINT_CLASS.test(names))
}

afterEach(() => {
  cleanup()
  unloadModelTab()
  vi.restoreAllMocks()
})

describe('which side each shape has', () => {
  it('sliders for an API agent, the session tools for a session agent, none for the two notices', () => {
    expect(modelTabSide('api')).toBe('sliders')
    expect(modelTabSide('session')).toBe('session-tools')
    expect(modelTabSide('session-off')).toBeNull()
    expect(modelTabSide('session-unknown')).toBeNull()
  })
})

describe('an API agent', () => {
  it('main: the Runtime choice, the model field and the profile rows; side: the five sliders and Advanced', async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, { configuration: API_AGENT, modelConfig: STORED_SETTINGS, sessionMode: ON })
    expect(within(main()).getByTestId('runtime-section')).toBeInTheDocument()
    expect(within(main()).getByTestId('model-field-value')).toHaveTextContent('kimi-k3')
    expect(within(main()).getByTestId('agent-profile-fields')).toBeInTheDocument()
    expect(within(main()).getByTestId('model-main-card')).toHaveTextContent('Where this agent runs and the model it answers with.')
    expect(within(side()).getByTestId('model-side-card')).not.toHaveTextContent('Where this agent runs')
    for (const name of SLIDERS) {
      expect(within(side()).getByRole('slider', { name })).toBeInTheDocument()
    }
    expect(within(side()).getByText('Advanced')).toBeInTheDocument()
    expect(within(main()).queryAllByRole('slider')).toHaveLength(0)
    expect(within(side()).queryByTestId('model-field')).not.toBeInTheDocument()
    expect(side().className).toContain('basis-[22rem]')
  })

  it('a pick in the main column and a slider in the side land in the one form, and one Save sends both', async () => {
    const loaded = await loadModelTab(apiMock())
    const page = renderModelTab(loaded, { configuration: API_AGENT, modelConfig: STORED_SETTINGS })
    fireEvent.click(within(main()).getByRole('button', { name: 'pick a model' }))
    fireEvent.change(within(side()).getByRole('slider', { name: 'Temperature' }), { target: { value: '1.2' } })
    expect(page.setModelConfig.mock.calls).toEqual([['model_id', 'picked-model'], ['provider', 'openrouter'], ['temperature', 1.2]])
    fireEvent.click(screen.getByRole('button', { name: 'save' }))
    expect(page.onSave).toHaveBeenCalledTimes(1)
    expect(page.onSave.mock.calls[0][0].model_config).toEqual({
      ...STORED_SETTINGS, model_id: 'picked-model', provider: 'openrouter', temperature: 1.2,
    })
  })

  it('with session mode off: no Runtime choice, and the model and sliders keep their columns', async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, { configuration: API_AGENT, modelConfig: STORED_SETTINGS, sessionMode: OFF })
    expect(screen.queryByTestId('runtime-section')).not.toBeInTheDocument()
    expect(within(main()).getByTestId('model-shape-api')).toBeInTheDocument()
    expect(within(side()).getAllByRole('slider')).toHaveLength(SLIDERS.length)
  })

  it('a viewer: the locked field and the profiles in main, the five values as text in the side', async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, { configuration: API_AGENT, modelConfig: STORED_SETTINGS, canEdit: false })
    expect(within(main()).getByTestId('runtime-read-only')).toHaveTextContent('API model')
    expect(within(main()).getByTestId('model-field')).toHaveAttribute('data-disabled', 'true')
    expect(within(main()).getByTestId('agent-profile-fields')).toBeInTheDocument()
    for (const id of SETTING_IDS) {
      expect(within(side()).getByTestId(`model-setting-${id}`)).toBeInTheDocument()
    }
    expect(screen.queryAllByRole('slider')).toHaveLength(0)
  })
})

describe('a session agent (session tools in the side: a list ticked once)', () => {
  it('main: Runtime, the line, CLI, Model (optional), the folder and the profiles; side: the session tools', async () => {
    const loaded = await loadModelTab(apiMock({ configuration: CLI_AGENT }))
    renderModelTab(loaded, { configuration: CLI_AGENT, modelConfig: STORED_SETTINGS, sessionMode: ON })
    expect(within(main()).getByTestId('runtime-section')).toBeInTheDocument()
    expect(within(main()).getByTestId('agent-model-session')).toBeInTheDocument()
    expect(within(main()).getByLabelText('CLI')).toBeInTheDocument()
    expect(within(main()).getByLabelText(/Model \(optional\)/)).toBeInTheDocument()
    expect(within(main()).getByLabelText(/Workspace folder/)).toBeInTheDocument()
    expect(within(main()).getByTestId('agent-profile-fields')).toBeInTheDocument()
    expect(within(side()).getByTestId('session-tools-section')).toBeInTheDocument()
    expect(within(main()).queryByTestId('session-tools-section')).not.toBeInTheDocument()
    expect(screen.queryAllByRole('slider')).toHaveLength(0)
    expect(side().className).toContain('basis-[28rem]')
  })

  it('a viewer: the CLI and folder as text in main, the session tools in the side', async () => {
    const loaded = await loadModelTab(apiMock({ configuration: CLI_AGENT }))
    renderModelTab(loaded, { configuration: CLI_AGENT, canEdit: false })
    expect(within(main()).getByTestId('cli-provider-read-only')).toHaveTextContent('claude')
    expect(within(main()).getByTestId('cli-worktree-read-only')).toBeInTheDocument()
    expect(within(side()).getByTestId('session-tools-section')).toBeInTheDocument()
  })

  it('switching to an API model keeps the columns and puts the sliders in the side, from the same form', async () => {
    const loaded = await loadModelTab(apiMock({ configuration: CLI_AGENT }))
    const page = renderModelTab(loaded, { configuration: CLI_AGENT, modelConfig: STORED_SETTINGS })
    fireEvent.click(within(main()).getByRole('radio', { name: /API model/ }))
    expect(page.setRuntimeField).toHaveBeenLastCalledWith('runtime', 'api')
    expect(within(side()).getByRole('slider', { name: 'Temperature' })).toHaveValue('0.3')
    expect(screen.queryByTestId('session-tools-section')).not.toBeInTheDocument()
  })
})

describe('the two notices draw no side', () => {
  it.each([
    ['session mode off', OFF, 'model-shape-session-off'],
    ['session mode not yet known', UNKNOWN, 'agent-model-session'],
  ])('%s: the card alone, at a readable width, with the profiles', async (_name, sessionMode, shown) => {
    const loaded = await loadModelTab(apiMock({ configuration: CLI_AGENT }))
    renderModelTab(loaded, { configuration: CLI_AGENT, modelConfig: STORED_SETTINGS, sessionMode })
    expect(screen.queryByTestId('tab-columns')).not.toBeInTheDocument()
    expect(screen.queryByTestId('tab-side')).not.toBeInTheDocument()
    const alone = screen.getByTestId('model-main-only')
    expect(alone.className).toContain(READABLE_CLASS)
    expect(within(alone).getByTestId(shown)).toBeInTheDocument()
    expect(within(alone).getByTestId('agent-profile-fields')).toBeInTheDocument()
    expect(screen.queryByTestId('model-side-card')).not.toBeInTheDocument()
  })
})

describe('no viewport breakpoint inside the tab (§4.9a)', () => {
  it.each([
    ['an API agent', API_AGENT],
    ['a session agent', CLI_AGENT],
  ])('%s: no class anywhere in the tab carries one', async (_name, configuration) => {
    const loaded = await loadModelTab(apiMock({ configuration }))
    renderModelTab(loaded, { configuration, modelConfig: STORED_SETTINGS, sessionMode: ON })
    expect(classesWithBreakpoints(screen.getByTestId('agent-tab-model'))).toEqual([])
  })

  it.each([true, false])('RuntimeChoice (canEdit %s) carries none, and its options are a pair laid out from its width', (canEdit) => {
    const { container } = render(<RuntimeChoice value="api" onChange={() => {}} canEdit={canEdit} />)
    expect(classesWithBreakpoints(container)).toEqual([])
    if (canEdit) {
      expect(within(screen.getByRole('radiogroup', { name: 'Runtime' })).getByTestId('runtime-options')).toBeInTheDocument()
    }
  })
})
