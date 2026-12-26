/**
 * PRD-293 US-405, US-210, US-216 — Settings → Models for a workspace's people, on the section frame: who sees
 * what (an owner or admin changes the workspace's part; an editor or viewer reads every row with who can change
 * it, with no buttons and no Save bar); a workspace key saved on its own, never empty, and removed only after
 * asking once; each control the model policy locks drawn as a locked row with the server's reason; the failed
 * first read, with Retry and no form.
 */
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn(), request: vi.fn() }))
const policyApi = vi.hoisted(() => ({ fetchModelPolicyResult: vi.fn() }))
const settingsApi = vi.hoisted(() => ({
  getSettingsByCategory: vi.fn(), bulkUpdateSettings: vi.fn(), resetSettingsToDefaults: vi.fn(), resetSetting: vi.fn(),
  saveSecret: vi.fn(), removeSecret: vi.fn(),
}))
const registry = vi.hoisted(() => ({ current: null as unknown }))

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
  ModelField: (props: { label: string; onChange: (model: string, provider: string) => void }) => (
    <button type="button" onClick={() => props.onChange('model-new', 'openai')}>{`Pick ${props.label}`}</button>
  ),
}))
vi.mock('@/components/settings/models/use-models-summary', () => ({
  useModelsSummary: () => ({ answer: null, loading: false, failed: false, retry: () => undefined }),
}))
vi.mock('@/components/settings/models/all-models-section', () => ({ AllModelsSection: () => <div data-testid="all-models" /> }))
vi.mock('@/components/settings/models/agents/cannot-run-section', () => ({ CannotRunSection: () => null }))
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
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn() } }))

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { MANAGERS_ONLY } from '../copy'
import {
  KEPT_REASON, MODEL_LOCK_REASON, REGISTRY, actionButtons, openModels, policy, renderModels, routeReads, savedKey,
} from './models-world'
import type { World } from './models-world'

function setWorld(world: World = {}) {
  routeReads(api.get, world)
  policyApi.fetchModelPolicyResult.mockResolvedValue({ policy: world.policy ?? policy(), ok: true })
}

async function providerCard(slug: string) {
  const blocks = await screen.findAllByTestId('provider-block')
  const block = blocks.find((element) => element.dataset.provider === slug)
  if (!block) throw new Error(`no card for ${slug}`)
  return within(block)
}

function saveBar() {
  return screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)
}

beforeEach(() => {
  window.localStorage.clear()
  Object.values(api).forEach((fn) => fn.mockReset())
  Object.values(settingsApi).forEach((fn) => fn.mockReset())
  policyApi.fetchModelPolicyResult.mockReset()
  registry.current = REGISTRY
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Models, who sees what', () => {
  // The section is told only whether the person reads the workspace (an editor or viewer) or changes it (an owner
  // or admin); the role itself is the shell's to turn into `readOnly`, tested with the shell.
  it('an owner or admin changes the workspace’s keys and switches, with no install card and no Save bar', async () => {
    setWorld()
    await openModels(false, false)
    const openai = await providerCard('openai')
    expect(openai.getByTestId('new-secret-form')).toBeInTheDocument()
    expect(within(openai.getByTestId('own-key-switch')).getByRole('switch')).toBeInTheDocument()
    expect(screen.queryByTestId('install-group')).toBeNull()
    expect(screen.queryByTestId('install-card-orchestrator_llm')).toBeNull()
    expect(screen.queryByTestId('model-lists-card')).toBeNull()
    expect(screen.queryByTestId('install-azure-card')).toBeNull()
    expect(settingsApi.getSettingsByCategory).not.toHaveBeenCalled()
    expect(saveBar()).toBeNull()
  })

  it('an editor or viewer reads every row with who can change it: no buttons, no field, no Save bar', async () => {
    setWorld({ keys: [savedKey(7, 'anthropic')] })
    await openModels(false, true)
    const anthropic = await providerCard('anthropic')
    expect(anthropic.getByTestId('secret-state')).toHaveTextContent('Set')
    const cards = within(screen.getByTestId('provider-cards'))
    expect(actionButtons(screen.getByTestId('provider-cards'))).toHaveLength(0)
    expect(cards.queryAllByRole('switch')).toHaveLength(0)
    expect(cards.queryAllByRole('textbox')).toHaveLength(0)
    expect(cards.getAllByText(MANAGERS_ONLY).length).toBeGreaterThan(0)
    const model = within(await screen.findByTestId('default-model-row'))
    expect(model.getByTestId('setting-row-value')).toHaveTextContent('model-a')
    expect(model.queryByRole('button')).toBeNull()
    expect(screen.getByTestId('all-models')).toBeInTheDocument()
    expect(saveBar()).toBeNull()
  })
})

describe('Settings → Models, a workspace key', () => {
  it('is saved on its own with its own Save, and the form has no Save bar', async () => {
    setWorld()
    api.post.mockResolvedValue(savedKey(9, 'openai'))
    await openModels(false)
    const openai = await providerCard('openai')
    fireEvent.change(openai.getByLabelText('New value for API key'), { target: { value: ' typed-key-value ' } })
    expect(saveBar()).toBeNull()
    await act(async () => { fireEvent.click(openai.getByRole('button', { name: 'Save key' })) })
    expect(api.post).toHaveBeenCalledOnce()
    expect(api.post).toHaveBeenCalledWith('/api/keys', { provider: 'openai', api_key: 'typed-key-value' })
    expect(settingsApi.bulkUpdateSettings).not.toHaveBeenCalled()
  })

  it('is never sent empty', async () => {
    setWorld()
    await openModels(false)
    const openai = await providerCard('openai')
    const save = openai.getByRole('button', { name: 'Save key' })
    expect(save).toBeDisabled()
    fireEvent.change(openai.getByLabelText('New value for API key'), { target: { value: '   ' } })
    expect(save).toBeDisabled()
    fireEvent.click(save)
    expect(api.post).not.toHaveBeenCalled()
  })

  it('is removed only after asking once', async () => {
    setWorld({ keys: [savedKey(7, 'anthropic')] })
    api.delete.mockResolvedValue(undefined)
    await openModels(false)
    const anthropic = await providerCard('anthropic')
    fireEvent.click(anthropic.getByRole('button', { name: 'Remove' }))
    expect(api.delete).not.toHaveBeenCalled()
    const ask = within(screen.getByTestId('remove-secret-confirm'))
    await act(async () => { fireEvent.click(ask.getByRole('button', { name: 'Remove' })) })
    expect(api.delete).toHaveBeenCalledOnce()
    expect(api.delete).toHaveBeenCalledWith('/api/keys/7')
  })
})

describe('Settings → Models, locked controls', () => {
  it('draws each locked control as a locked row with the server’s reason, and hides none', async () => {
    setWorld({ policy: policy({ workspace_keys: KEPT_REASON, use_own_key: KEPT_REASON, model: MODEL_LOCK_REASON }) })
    await openModels(false)
    const openai = await providerCard('openai')
    const key = within(openai.getByTestId('workspace-key'))
    expect(key.getByTestId('setting-row-locked')).toHaveTextContent(KEPT_REASON)
    expect(key.queryByTestId('new-secret-form')).toBeNull()
    const own = within(openai.getByTestId('own-key-switch'))
    expect(own.getByTestId('setting-row-locked')).toHaveTextContent(KEPT_REASON)
    expect(own.getByRole('switch')).toBeDisabled()
    expect(await providerCard('anthropic')).toBeTruthy()
    expect(await screen.findByTestId('default-model-restricted')).toHaveTextContent(MODEL_LOCK_REASON)
  })
})

describe('Settings → Models, the first read', () => {
  it('a failed first read shows the failed card with Retry and no form; Retry reads again', async () => {
    setWorld({ keys: new Error('down') })
    renderModels(false)
    const retry = await screen.findByRole('button', { name: 'Retry' })
    expect(screen.queryByTestId('provider-cards')).toBeNull()
    expect(screen.queryByTestId('default-model')).toBeNull()
    expect(saveBar()).toBeNull()
    const before = api.get.mock.calls.filter(([path]) => path === '/api/keys').length
    fireEvent.click(retry)
    await waitFor(() => {
      expect(api.get.mock.calls.filter(([path]) => path === '/api/keys').length).toBeGreaterThan(before)
    })
  })
})
