/**
 * PRD-274 — the "Runtime profile" choice (Full / Lean) of a saved agent, on the agent page's Model tab,
 * under either runtime.
 *
 * An absent or `full` profile shows Full. The pick rides the page's settings form, so the page's Save
 * sends `configuration.runtime_profile` only when the person chose one, beside everything it already
 * sent. A system agent is never lean (the backend says so), so its choice is fixed at Full and cannot be
 * saved. The Runtime choice is drawn only while session mode is on; the profile always is.
 *
 * PRD-290: moved from the configuration popup's wiring to the page's (`model-tab-stand-in.tsx`).
 */
import { describe, it, expect, vi, afterEach } from 'vitest'
import { cleanup, screen, fireEvent, waitFor } from '@testing-library/react'

import {
  loadModelTab, renderModelTab, unloadModelTab, lastSavedConfiguration, DEFAULT_AGENT_ID, type LoadedModelTab, type RenderedModelTab,
} from '@/components/agents/page/tabs/model/__tests__/model-tab-stand-in'

const AGENT_ID = DEFAULT_AGENT_ID

type Detail = Record<string, unknown>

/**
 * apiClient.request by path: the saved agent (or its failure), the memory profiles listed beside
 * the runtime profile, and the session-mode reads of a cli agent.
 */
function apiMock(saved: Detail | Error) {
  return vi.fn(async (path: string) => {
    if (path === '/api/v1/cli-hosts/health') return { registry: [], providers_online: [] }
    if (path === '/api/v1/cli-hosts/settings') return { session_tools: [] }
    if (path === '/api/v1/memory/profiles') return { profiles: [], enabled: true }
    if (path === `/api/agents/${AGENT_ID}`) {
      if (saved instanceof Error) throw saved
      return saved
    }
    throw new Error(`unexpected path ${path}`)
  })
}

/** Session mode as the server answers it: on for a local install with it on, off for a hosted one. */
type Install = 'session mode on' | 'hosted'

const load = (request: ReturnType<typeof apiMock>) => loadModelTab(request)

afterEach(() => {
  cleanup()
  unloadModelTab()
  vi.restoreAllMocks()
})

const INSTALLS: Record<Install, { on: boolean; failed: boolean }> = {
  'session mode on': { on: true, failed: false },
  hosted: { on: false, failed: false },
}

/** The Model tab of the saved agent, on the page's settings form (see model-tab-stand-in.tsx). */
function renderForm(mod: LoadedModelTab, configuration: Detail, install: Install = 'session mode on') {
  return renderModelTab(mod, { configuration, sessionMode: INSTALLS[install] })
}

/** What the save sent before this change for the same configuration: the baseline a pick adds to. */
function fragmentBefore(mod: LoadedModelTab, configuration: Detail) {
  return mod.runtime.runtimeConfiguration(mod.runtime.runtimeFieldsFromConfiguration(configuration))
}

const radio = (name: 'Full' | 'Lean') => screen.getByRole('radio', { name })

/** Press the page's save and return the configuration fragment it sent. */
function save(page: RenderedModelTab) {
  fireEvent.click(screen.getByRole('button', { name: 'save' }))
  return lastSavedConfiguration(page)
}

const API_AGENT = { runtime: 'api' }
const CLI_AGENT = { runtime: 'cli', provider: 'claude' }

describe('Runtime profile: what it shows', () => {
  it('an agent with no profile shows Full, and an untouched agent saves no profile', async () => {
    const mod = await load(apiMock({ configuration: API_AGENT }))
    const onSave = renderForm(mod, API_AGENT)
    await waitFor(() => expect(radio('Full')).toBeChecked())
    expect(radio('Lean')).not.toBeChecked()
    expect(radio('Lean')).toBeEnabled()
    expect(save(onSave)).toEqual({ runtime: 'api' })
  })

  it('an agent saved as full shows Full', async () => {
    const configuration = { ...API_AGENT, runtime_profile: 'full' }
    const mod = await load(apiMock({ configuration }))
    renderForm(mod, configuration)
    await waitFor(() => expect(radio('Full')).toBeChecked())
    expect(radio('Lean')).not.toBeChecked()
  })

  it('an agent saved as lean shows Lean', async () => {
    const configuration = { ...API_AGENT, runtime_profile: 'lean' }
    const mod = await load(apiMock({ configuration }))
    renderForm(mod, configuration)
    await waitFor(() => expect(radio('Lean')).toBeChecked())
    expect(radio('Full')).not.toBeChecked()
  })

  it('labels it "Runtime profile", apart from the Runtime choice, with the help text under it', async () => {
    const mod = await load(apiMock({ configuration: API_AGENT }))
    renderForm(mod, API_AGENT)
    expect(await screen.findByRole('radiogroup', { name: 'Runtime profile' })).toBeInTheDocument()
    expect(screen.getByRole('radiogroup', { name: 'Runtime' })).toBeInTheDocument()
    expect(
      screen.getByText(
        "Lean agents answer inside a product's app through its server key: only the tools you grant, no Auto personality.",
      ),
    ).toBeInTheDocument()
  })

  it('shows where session mode is off too (hosted), where the Runtime choice is not drawn', async () => {
    const mod = await load(apiMock({ configuration: API_AGENT }))
    renderForm(mod, API_AGENT, 'hosted')
    await waitFor(() => expect(radio('Full')).toBeChecked())
    expect(screen.queryByTestId('runtime-section')).not.toBeInTheDocument()
  })
})

describe('Runtime profile: saving through the existing save', () => {
  it('choosing Lean adds runtime_profile "lean" to what an api agent already sends, and nothing else', async () => {
    const mod = await load(apiMock({ configuration: API_AGENT }))
    const onSave = renderForm(mod, API_AGENT, 'hosted')
    await waitFor(() => expect(radio('Lean')).toBeEnabled())
    fireEvent.click(radio('Lean'))
    expect(radio('Lean')).toBeChecked()
    expect(save(onSave)).toEqual({ ...fragmentBefore(mod, API_AGENT), runtime_profile: 'lean' })
  })

  it('choosing Lean adds runtime_profile "lean" to what a cli agent already sends, and nothing else', async () => {
    const mod = await load(apiMock({ configuration: CLI_AGENT }))
    const onSave = renderForm(mod, CLI_AGENT)
    await waitFor(() => expect(radio('Lean')).toBeEnabled())
    fireEvent.click(radio('Lean'))
    expect(save(onSave)).toEqual({ ...fragmentBefore(mod, CLI_AGENT), runtime_profile: 'lean' })
  })

  it('choosing Full on a lean agent saves runtime_profile "full"', async () => {
    const configuration = { ...API_AGENT, runtime_profile: 'lean' }
    const mod = await load(apiMock({ configuration }))
    const onSave = renderForm(mod, configuration)
    await waitFor(() => expect(radio('Lean')).toBeChecked())
    fireEvent.click(radio('Full'))
    expect(radio('Full')).toBeChecked()
    expect(save(onSave)).toEqual({ ...fragmentBefore(mod, configuration), runtime_profile: 'full' })
  })
})

describe('Runtime profile: a system agent', () => {
  it('shows Full, disabled, with the reason, whatever its configuration says, and cannot save Lean', async () => {
    const configuration = { ...API_AGENT, runtime_profile: 'lean' }
    const mod = await load(apiMock({ is_system_agent: true, configuration }))
    const onSave = renderForm(mod, configuration)
    // the choice is disabled while the agent loads too: wait for the system agent's reason first
    expect(await screen.findByText('A system agent always runs Full.')).toBeInTheDocument()
    expect(radio('Full')).toBeChecked()
    expect(radio('Full')).toBeDisabled()
    expect(radio('Lean')).toBeDisabled()
    fireEvent.click(radio('Lean'))
    expect(radio('Lean')).not.toBeChecked()
    expect(save(onSave)).not.toHaveProperty('runtime_profile')
  })
})

describe('Runtime profile: a failed read', () => {
  it('keeps the choice disabled, shows nothing as chosen, and says why', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const mod = await load(apiMock(new Error('agent read failed')))
    const onSave = renderForm(mod, API_AGENT, 'hosted')
    expect(await screen.findByTestId('runtime-profile-locked')).toHaveTextContent("Couldn't load this agent's runtime profile")
    expect(radio('Full')).toBeDisabled()
    expect(radio('Full')).not.toBeChecked()
    expect(radio('Lean')).not.toBeChecked()
    fireEvent.click(radio('Lean'))
    expect(save(onSave)).not.toHaveProperty('runtime_profile')
  })
})
