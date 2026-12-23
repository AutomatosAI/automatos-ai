/**
 * PRD-291 §4.9a, US-403 — the Model tab laid out from its own width. Main: the model, where it runs, the
 * profile. Side: an API agent's five sliders, or a session agent's tools, which say so while they load or
 * when the read failed, and go when there is nothing to draw. The two notices draw no side. The columns are
 * always drawn, so the main card stays mounted when the side comes or goes. Both columns write the one
 * settings form, and one Save sends it. No viewport breakpoint class arranges anything inside the tab.
 */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { SESSION_TOOLS_FAILED, SESSION_TOOLS_LOADING } from '../model-copy'
import { modelTabSide } from '../model-tab-model'
import { RuntimeChoice } from '../runtime-choice'
import { loadModelTab, renderModelTab, unloadModelTab, type Detail } from './model-tab-stand-in'

const API_AGENT = { runtime: 'api' }
const CLI_AGENT = { runtime: 'cli', provider: 'claude', working_directory: '/w' }
/** The main column's cap when it has no side (`components/shared/page/columns.tsx`). */
const MAIN_ALONE_CAP = 'max-w-[48rem]'
const GROUPS = {
  enabled: ['data'],
  is_default: true,
  available: [{ id: 'data', label: 'Data', description: "Query the workspace's connected databases.", tools: ['query_database'] }],
}
/** A saved session agent whose tools have something to draw: one group to tick, and no gaps to preview. */
const SESSION_SAVED = { configuration: CLI_AGENT, session_tool_groups: GROUPS, session_tool_gaps: [] }
const SKILL_GAP = { kind: 'skill', skill: 'web-research', tools: [], instead: { platform_submit_report: 'submit_report' } }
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
    expect(within(main()).getByTestId('model-main-card')).toHaveTextContent('The model this agent answers with.')
    expect(within(main()).getByTestId('model-card-runtime')).toHaveTextContent('Where this agent runs.')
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
    const loaded = await loadModelTab(apiMock(SESSION_SAVED))
    renderModelTab(loaded, { configuration: CLI_AGENT, modelConfig: STORED_SETTINGS, sessionMode: ON })
    expect(within(main()).getByTestId('runtime-section')).toBeInTheDocument()
    expect(within(main()).getByTestId('agent-model-session')).toBeInTheDocument()
    expect(within(main()).getByLabelText('CLI')).toBeInTheDocument()
    expect(within(main()).getByLabelText(/Model \(optional\)/)).toBeInTheDocument()
    expect(within(main()).getByLabelText(/Workspace folder/)).toBeInTheDocument()
    expect(within(main()).getByTestId('agent-profile-fields')).toBeInTheDocument()
    expect(await within(side()).findByTestId('session-tool-groups')).toBeInTheDocument()
    expect(within(side()).getByTestId('session-tools-section')).toBeInTheDocument()
    await waitFor(() => expect(within(side()).queryByTestId('session-tools-loading')).not.toBeInTheDocument())
    expect(within(main()).queryByTestId('session-tools-section')).not.toBeInTheDocument()
    expect(screen.queryAllByRole('slider')).toHaveLength(0)
    expect(side().className).toContain('basis-[28rem]')
  })

  it('a viewer: the CLI and folder as text in main, the session tools in the side', async () => {
    const loaded = await loadModelTab(apiMock(SESSION_SAVED))
    renderModelTab(loaded, { configuration: CLI_AGENT, canEdit: false })
    expect(within(main()).getByTestId('cli-provider-read-only')).toHaveTextContent('claude')
    expect(within(main()).getByTestId('cli-worktree-read-only')).toBeInTheDocument()
    expect(await within(side()).findByTestId('session-tool-groups-read-only')).toBeInTheDocument()
  })

  it('switching to an API model keeps the columns and puts the sliders in the side, from the same form', async () => {
    const loaded = await loadModelTab(apiMock(SESSION_SAVED))
    const page = renderModelTab(loaded, { configuration: CLI_AGENT, modelConfig: STORED_SETTINGS })
    fireEvent.click(within(main()).getByRole('radio', { name: /API model/ }))
    expect(page.setRuntimeField).toHaveBeenLastCalledWith('runtime', 'api')
    expect(within(side()).getByRole('slider', { name: 'Temperature' })).toHaveValue('0.3')
    expect(screen.queryByTestId('session-tools-section')).not.toBeInTheDocument()
  })
})

describe('the session side is never an empty box', () => {
  it('says it is loading while the reads are out, then draws the tools', async () => {
    const loaded = await loadModelTab(apiMock(SESSION_SAVED))
    renderModelTab(loaded, { configuration: CLI_AGENT })
    expect(within(side()).getByTestId('session-tools-loading')).toHaveTextContent(SESSION_TOOLS_LOADING)
    expect(await within(side()).findByTestId('session-tool-groups')).toBeInTheDocument()
    await waitFor(() => expect(screen.queryByTestId('session-tools-loading')).not.toBeInTheDocument())
  })

  it('draws no side once the reads answer with nothing to draw, and the main stays', async () => {
    const loaded = await loadModelTab(apiMock({ configuration: CLI_AGENT }))
    renderModelTab(loaded, { configuration: CLI_AGENT, sessionToolGaps: null })
    expect(within(side()).getByTestId('session-tools-loading')).toBeInTheDocument()
    const folder = screen.getByLabelText(/Workspace folder/)
    await waitFor(() => expect(screen.queryByTestId('tab-side')).not.toBeInTheDocument())
    expect(screen.queryByTestId('model-side-card')).not.toBeInTheDocument()
    expect(within(main()).getByLabelText(/Workspace folder/)).toBe(folder)
    expect(main()).toHaveClass(MAIN_ALONE_CAP)
  })

  it("keeps a side when only a skill's gap line has something to say", async () => {
    const loaded = await loadModelTab(apiMock({ configuration: CLI_AGENT }))
    renderModelTab(loaded, { configuration: CLI_AGENT, sessionToolGaps: [SKILL_GAP] })
    await waitFor(() => expect(screen.queryByTestId('session-tools-loading')).not.toBeInTheDocument())
    expect(within(side()).getByTestId('session-tool-gaps')).toHaveTextContent('web-research')
  })

  it("says the read failed when the saved agent's read fails", async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    const request = apiMock({ configuration: CLI_AGENT })
    const failing = vi.fn(async (path: string) => {
      if (path === '/api/agents/7') throw new Error('500')
      return request(path)
    })
    const loaded = await loadModelTab(failing)
    renderModelTab(loaded, { configuration: CLI_AGENT })
    expect(await within(side()).findByTestId('session-tools-failed')).toHaveTextContent(SESSION_TOOLS_FAILED)
    expect(screen.queryByTestId('session-tools-loading')).not.toBeInTheDocument()
  })

  it('reads which side a session agent has from where its reads stand', () => {
    expect(modelTabSide('session', 'loading')).toBe('session-tools')
    expect(modelTabSide('session', 'failed')).toBe('session-tools')
    expect(modelTabSide('session', 'tools')).toBe('session-tools')
    expect(modelTabSide('session', 'nothing')).toBeNull()
    expect(modelTabSide('api', 'nothing')).toBe('sliders')
  })
})

describe('the two notices draw no side, in the same columns', () => {
  it.each([
    ['session mode off', OFF, 'model-shape-session-off'],
    ['session mode not yet known', UNKNOWN, 'agent-model-session'],
  ])('%s: the columns with the card alone in main, held to a card width, with the profiles', async (_name, sessionMode, shown) => {
    const loaded = await loadModelTab(apiMock({ configuration: CLI_AGENT }))
    renderModelTab(loaded, { configuration: CLI_AGENT, modelConfig: STORED_SETTINGS, sessionMode })
    expect(screen.getByTestId('tab-columns')).toContainElement(main())
    expect(screen.queryByTestId('tab-side')).not.toBeInTheDocument()
    expect(main()).toHaveClass(MAIN_ALONE_CAP)
    expect(within(main()).getByTestId(shown)).toBeInTheDocument()
    expect(within(main()).getByTestId('agent-profile-fields')).toBeInTheDocument()
    expect(screen.queryByTestId('model-side-card')).not.toBeInTheDocument()
  })
})

describe('the main stays mounted when the side comes (TabColumns side={null})', () => {
  it('"Move to an API model" adds the sliders beside the same card, and the profile rows are not read again', async () => {
    const request = apiMock({ configuration: CLI_AGENT })
    const loaded = await loadModelTab(request)
    renderModelTab(loaded, { configuration: CLI_AGENT, modelConfig: STORED_SETTINGS, sessionMode: OFF })
    const profileReads = () => request.mock.calls.filter(([path]) => path === '/api/agents/7').length
    await waitFor(() => expect(screen.getByRole('radio', { name: 'Full' })).toBeChecked())
    expect(profileReads()).toBe(1)
    const card = screen.getByTestId('model-main-card')
    const profiles = screen.getByTestId('agent-profile-fields')
    expect(screen.queryByTestId('tab-side')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Move to an API model' }))
    expect(within(side()).getAllByRole('slider')).toHaveLength(SLIDERS.length)
    expect(screen.getByTestId('model-main-card')).toBe(card)
    expect(screen.getByTestId('agent-profile-fields')).toBe(profiles)
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)) })
    expect(profileReads()).toBe(1)
    expect(screen.getByRole('radio', { name: 'Full' })).toBeChecked()
  })
})

describe('no viewport breakpoint inside the tab (§4.9a)', () => {
  it.each([
    ['an API agent', API_AGENT],
    ['a session agent', CLI_AGENT],
  ])('%s: no class anywhere in the tab carries one', async (_name, configuration) => {
    const loaded = await loadModelTab(apiMock({ ...SESSION_SAVED, configuration }))
    renderModelTab(loaded, { configuration, modelConfig: STORED_SETTINGS, sessionMode: ON })
    if (configuration.runtime === 'cli') await screen.findByTestId('session-tool-groups')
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
