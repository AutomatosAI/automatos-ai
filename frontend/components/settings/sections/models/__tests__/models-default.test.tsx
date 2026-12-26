/**
 * PRD-293 US-405 (PRD-287 §4.5, D23) — Settings → Models, the parts around the providers: the default model (the
 * model Auto runs on) saved at once as the pair a pick hands back, Reset to the install's default only while it
 * differs, "follows this install's default" from the read's own flag; a `?model=` address opens a model's details
 * for an owner or admin and not for a reader; how many models this workspace can use, for a reader too; and the
 * agents that cannot run, drawn before the default model, linking to their provider's card.
 */
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn(), request: vi.fn() }))
const policyApi = vi.hoisted(() => ({ fetchModelPolicyResult: vi.fn() }))
const settingsApi = vi.hoisted(() => ({
  getSettingsByCategory: vi.fn(), bulkUpdateSettings: vi.fn(), resetSettingsToDefaults: vi.fn(), resetSetting: vi.fn(),
}))
const registry = vi.hoisted(() => ({ current: null as unknown }))
const nav = vi.hoisted(() => ({ search: '' }))
const summary = vi.hoisted(() => ({ current: null as unknown, failed: false, retry: vi.fn() }))

vi.mock('@/lib/theme-host/api', async (actual) => ({ ...(await actual<object>()), useStepUp: <T,>(action: T): T => action }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/api/system-settings', () => settingsApi)
vi.mock('@/lib/api/model-policy', async (actual) => ({ ...(await actual<object>()), ...policyApi }))
vi.mock('@/hooks/use-provider-registry', async (actual) => ({
  ...(await actual<object>()), useProviderRegistry: () => registry.current,
}))
vi.mock('@/lib/llm-defaults', async (actual) => ({
  ...(await actual<object>()), fetchPlatformDefaultRoute: () => Promise.resolve({ provider: 'openai', model_id: 'model-a' }),
}))
vi.mock('@/components/settings/models/agents/use-move-agents', async (actual) => ({
  ...(await actual<object>()), refreshAgentReads: () => undefined,
}))
vi.mock('@/components/models/model-field', () => ({
  ModelField: (props: {
    label: string
    followsInstallDefault?: boolean
    value: { model_id: string | null; provider: string | null }
    onChange: (model: string, provider: string) => void
  }) => (
    <button type="button" data-testid="model-field" data-follows={String(Boolean(props.followsInstallDefault))}
      data-model={props.value.model_id ?? ''} onClick={() => props.onChange('model-new', 'anthropic')}>
      {`Pick ${props.label}`}
    </button>
  ),
}))
vi.mock('@/components/settings/models/use-models-summary', () => ({
  useModelsSummary: () => ({ answer: summary.current, loading: false, failed: summary.failed, retry: summary.retry }),
}))
vi.mock('@/components/settings/models/all-models-section', () => ({
  AllModelsSection: ({ linkedModel }: { linkedModel: string | null }) => (
    <div data-testid="all-models" data-linked={linkedModel ?? ''} />
  ),
}))
vi.mock('@/components/settings/models/agents/key-follow-up-dialog', () => ({ KeyFollowUpDialog: () => null }))
vi.mock('@/components/settings/models/azure/azure-deployments', () => ({ AzureDeployments: () => null }))
vi.mock('@/components/settings/own-server/own-server-models-dialog', () => ({ OwnServerModelsDialog: () => null }))
vi.mock('@/components/settings/WhereCallsGoCard', () => ({ WhereCallsGoCard: () => null }))
vi.mock('@/components/settings/models/limit/use-model-limit', () => ({
  useModelLimit: () => ({
    loading: false, failed: false, read: { limited: false, can_change: true, models: [] },
    retry: () => undefined, refresh: () => undefined,
  }),
}))
vi.mock('@/components/settings/models/limit/use-limit-change', () => ({
  useLimitChange: () => ({
    busy: false, error: null, pending: null, askSwitch: () => undefined, askRemove: () => undefined,
    confirm: () => undefined, cancel: () => undefined,
  }),
}))
vi.mock('@/components/settings/models/limit/limit-change-dialog', () => ({ LimitChangeDialog: () => null }))
vi.mock('@/components/settings/models/limit/limit-list', () => ({ LimitList: () => null }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { id: 'w1' } }) }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/models',
  useSearchParams: () => new URLSearchParams(nav.search),
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn() } }))

import { answer, group } from '@/components/models/__tests__/model-fixtures'
import { CANNOT_RUN_PATH } from '@/components/settings/models/agents/agent-move-types'
import { DEFAULT_LABEL, usableSummary } from '../copy'
import { REGISTRY, policy, renderModels, routeReads } from './models-world'
import type { World } from './models-world'

const ORCHESTRATOR_PATH = '/api/workspaces/current/orchestrator'
const ON_SONNET = { provider: 'anthropic', model_id: 'claude-sonnet', follows_install_default: false }
const STOPPED = {
  agent_id: 7, name: 'Writer', provider: 'openai', provider_label: 'OpenAI', model_id: 'gpt-x', is_auto: false,
  reason: { code: 'not_callable', message: 'No API key for OpenAI gpt-x.' }, fix: null,
}

function setWorld(world: World = {}, cannotRun: unknown = null) {
  routeReads(api.get, world)
  const routed = api.get.getMockImplementation() as (path: string) => Promise<unknown>
  api.get.mockImplementation((path: string) => {
    if (!path.startsWith(CANNOT_RUN_PATH)) return routed(path)
    return Promise.resolve(cannotRun ?? { agents: [], total: 0, more: 0, listed_max: 100, running_by_fallback: [], limited: false })
  })
  policyApi.fetchModelPolicyResult.mockResolvedValue({ policy: world.policy ?? policy(), ok: true })
}

async function defaultRow() {
  return within(await screen.findByTestId('default-model-row'))
}

beforeEach(() => {
  window.localStorage.clear()
  Object.values(api).forEach((fn) => fn.mockReset())
  Object.values(settingsApi).forEach((fn) => fn.mockReset())
  policyApi.fetchModelPolicyResult.mockReset()
  registry.current = REGISTRY
  nav.search = ''
  summary.current = null
  summary.failed = false
  summary.retry.mockReset()
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Models, the default model', () => {
  it('saves a pick as Auto’s model at once, sending only the pair', async () => {
    setWorld({ autoLlm: ON_SONNET })
    api.put.mockResolvedValue({})
    renderModels(false)
    const row = await defaultRow()
    await waitFor(() => expect(row.getByTestId('model-field')).toHaveAttribute('data-model', 'claude-sonnet'))
    await act(async () => { fireEvent.click(row.getByRole('button', { name: `Pick ${DEFAULT_LABEL}` })) })
    expect(api.put).toHaveBeenCalledOnce()
    expect(api.put).toHaveBeenCalledWith(ORCHESTRATOR_PATH, { llm: { provider: 'anthropic', model_id: 'model-new' } })
  })

  it('resets to the install’s default while it differs', async () => {
    setWorld({ autoLlm: ON_SONNET })
    api.put.mockResolvedValue({})
    renderModels(false)
    const row = await defaultRow()
    expect(await row.findByTestId('changed-chip')).toBeInTheDocument()
    await act(async () => { fireEvent.click(await row.findByRole('button', { name: `Reset ${DEFAULT_LABEL}` })) })
    expect(api.put).toHaveBeenCalledWith(ORCHESTRATOR_PATH, { llm: { provider: 'openai', model_id: 'model-a' } })
  })

  it('says it follows the install’s default when the read says so, and offers no reset', async () => {
    setWorld()
    renderModels(false)
    const row = await defaultRow()
    await waitFor(() => expect(row.getByTestId('model-field')).toHaveAttribute('data-follows', 'true'))
    expect(row.queryByRole('button', { name: `Reset ${DEFAULT_LABEL}` })).toBeNull()
  })

  it('the default’s own model, chosen on purpose, does not read as following it', async () => {
    setWorld({ autoLlm: { provider: 'openai', model_id: 'model-a', follows_install_default: false } })
    renderModels(false)
    const row = await defaultRow()
    await waitFor(() => expect(row.getByTestId('model-field')).toHaveAttribute('data-model', 'model-a'))
    expect(row.getByTestId('model-field')).toHaveAttribute('data-follows', 'false')
    expect(await row.findByRole('button', { name: `Reset ${DEFAULT_LABEL}` })).toBeInTheDocument()
  })
})

describe('Settings → Models, a `model` address', () => {
  it('opens that model’s details for an owner or admin', async () => {
    nav.search = 'model=anthropic%3Aclaude-haiku'
    setWorld()
    renderModels(false, false)
    expect(await screen.findByTestId('all-models')).toHaveAttribute('data-linked', 'anthropic:claude-haiku')
  })

  it('opens nothing for a person who reads the section only', async () => {
    nav.search = 'model=anthropic%3Aclaude-haiku'
    setWorld()
    renderModels(false, true)
    expect(await screen.findByTestId('all-models')).toHaveAttribute('data-linked', '')
  })
})

describe('Settings → Models, the side column', () => {
  it('a reader reads how many models this workspace can use', async () => {
    summary.current = answer([], [group({ provider: 'anthropic', label: 'Anthropic', model_count: 2 })])
    setWorld()
    renderModels(false, true)
    expect(await screen.findByTestId('models-usable')).toHaveTextContent(usableSummary(2, 1))
  })

  it('says when how many models it can use could not be read, and Retry reads it again', async () => {
    summary.failed = true
    setWorld()
    renderModels(false)
    const failed = within(await screen.findByTestId('models-usable-failed'))
    expect(failed.getByRole('alert')).toHaveTextContent('How many models this workspace can use could not be read.')
    fireEvent.click(failed.getByRole('button', { name: 'Retry' }))
    expect(summary.retry).toHaveBeenCalledTimes(1)
  })
})

describe('Settings → Models, agents that cannot run', () => {
  it('are drawn before the default model, and the link reaches the provider’s card', async () => {
    setWorld({}, { agents: [STOPPED], total: 1, more: 0, listed_max: 100, running_by_fallback: [], limited: false })
    renderModels(false)
    const section = await screen.findByTestId('cannot-run')
    const model = await screen.findByTestId('default-model')
    expect(section.compareDocumentPosition(model) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    const href = within(section).getByTestId('cannot-run-provider-link').getAttribute('href') ?? ''
    const cards = await screen.findAllByTestId('provider-block')
    const openai = cards.find((element) => element.dataset.provider === 'openai') as HTMLElement
    expect(openai).toContainElement(document.getElementById(href.slice(1)))
  })

  it('are not drawn when no agent is stopped', async () => {
    setWorld()
    renderModels(false)
    await screen.findByTestId('default-model')
    expect(screen.queryByTestId('cannot-run')).toBeNull()
  })
})
