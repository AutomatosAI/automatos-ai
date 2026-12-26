/**
 * PRD-293 US-405, US-111 — Settings → Models for the install's operator: the cards "For the whole install" stay
 * usable for an operator who only reads the workspace; a workspace key is saved on its own and never with the
 * section's Save; the reranking switch saves at once and the Cohere key goes to the install's key route; a row set
 * here offers Reset and a row the environment holds does not; the leave question with an unsaved change; a failed
 * read of the install's rows fails only the install's cards; a locked install key says why. Save sends only the
 * rows a person edited, each marked `set_here` (D24), a row typed back to the value it shows too; a tier's model is
 * picked, never typed, and sends its provider and model together; top-p and the penalties are never drawn; the
 * embeddings provider names your own model server; the model lists, the install's keys and its Azure card.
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
const summary = vi.hoisted(() => ({ current: null as unknown }))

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
  ModelField: (props: { label: string; purpose: string; onChange: (model: string, provider: string) => void }) => (
    <button type="button" data-purpose={props.purpose} onClick={() => props.onChange('model-new', 'openai')}>
      {`Pick ${props.label}`}
    </button>
  ),
}))
vi.mock('@/components/settings/models/use-models-summary', () => ({
  useModelsSummary: () => ({ answer: summary.current, loading: false, failed: false, retry: () => undefined }),
}))
vi.mock('@/components/settings/models/all-models-section', () => ({ AllModelsSection: () => <div data-testid="all-models" /> }))
vi.mock('@/components/settings/models/agents/cannot-run-section', () => ({ CannotRunSection: () => null }))
vi.mock('@/components/settings/models/agents/key-follow-up-dialog', () => ({ KeyFollowUpDialog: () => null }))
vi.mock('@/components/settings/models/azure/azure-deployments', () => ({
  AzureDeployments: ({ scope }: { scope: string }) => <div data-testid={`azure-${scope}`} />,
}))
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
vi.mock('@/components/workspace-provider', () => {
  const read = () => ({ workspace: { id: 'w1' } })
  // The closed Azure card says how many deployments are named, so the page reads them under the workspace's key.
  return { useWorkspace: read, useWorkspaceOptional: read }
})
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/models',
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn() } }))

import { toast } from 'sonner'
import { LOCKED_BY_ENVIRONMENT } from '@/components/settings/parts/parts-copy'
import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { answer } from '@/components/models/__tests__/model-fixtures'
import { OWN_SERVER_LABEL } from '@/components/settings/own-server/own-server-types'
import { UNLOCKED_MODEL_POLICY, modelPolicyNoticeText } from '@/lib/api/model-policy'
import type { ModelPolicy } from '@/lib/api/model-policy'
import { LIST_NEVER_UPDATED, autoModelsMoved } from '../copy'
import {
  INSTALL_ROWS, KEPT_REASON, REGISTRY, actionButtons, openModels, policy, routeReads, row, savedKey, withRow, withRows,
} from './models-world'
import type { World } from './models-world'

function setWorld(world: World = {}, rows: typeof INSTALL_ROWS = INSTALL_ROWS) {
  routeReads(api.get, world)
  policyApi.fetchModelPolicyResult.mockResolvedValue({ policy: world.policy ?? policy(), ok: true })
  settingsApi.getSettingsByCategory.mockResolvedValue(rows)
  settingsApi.bulkUpdateSettings.mockResolvedValue({ message: 'ok', settings: [] })
  settingsApi.resetSetting.mockResolvedValue({ message: 'ok', settings: [] })
}

async function part(testId: string) {
  return within(await screen.findByTestId(testId))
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
  summary.current = null
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Models, the operator’s cards', () => {
  it('gives an operator who only reads this workspace working install cards, and read-only workspace cards', async () => {
    setWorld()
    await openModels(true, true)
    const rerank = await part('rerank-switch')
    expect(rerank.getByRole('switch')).not.toBeDisabled()
    const auto = await part('install-card-orchestrator_llm')
    fireEvent.change(auto.getByLabelText('Temperature'), { target: { value: '0.9' } })
    expect(saveBar()).not.toBeNull()
    expect(actionButtons(screen.getByTestId('provider-cards'))).toHaveLength(0)
  })

  it('saves a workspace key on its own, and the section’s Save sends the install rows without it', async () => {
    setWorld()
    api.post.mockResolvedValue(savedKey(9, 'openai'))
    await openModels(true)
    const auto = await part('install-card-orchestrator_llm')
    fireEvent.change(auto.getByLabelText('Temperature'), { target: { value: '0.9' } })
    const blocks = await screen.findAllByTestId('provider-block')
    const openai = within(blocks.find((element) => element.dataset.provider === 'openai') as HTMLElement)
    fireEvent.change(openai.getByLabelText('New value for API key'), { target: { value: 'typed-key-value' } })
    await act(async () => { fireEvent.click(openai.getByRole('button', { name: 'Save key' })) })
    expect(api.post).toHaveBeenCalledOnce()
    expect(settingsApi.bulkUpdateSettings).not.toHaveBeenCalled()
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    expect(settingsApi.bulkUpdateSettings).toHaveBeenCalledOnce()
    expect(settingsApi.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 13, value: '0.9', set_here: true }])
    expect(api.post).toHaveBeenCalledOnce()
  })

  it('saves the reranking switch at once, alone, and sends the Cohere key to the install’s key route', async () => {
    setWorld({ installStatus: { openai: { configured: true } } })
    api.put.mockResolvedValue({})
    await openModels(true)
    const rerank = await part('rerank-switch')
    await act(async () => { fireEvent.click(rerank.getByRole('switch')) })
    expect(settingsApi.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 32, value: 'false', set_here: true }])
    expect(saveBar()).toBeNull()
    const cohere = await part('cohere-key')
    fireEvent.change(cohere.getByLabelText('New value for Cohere key'), { target: { value: ' typed-cohere-value ' } })
    await act(async () => { fireEvent.click(cohere.getByRole('button', { name: 'Save key' })) })
    expect(api.put).toHaveBeenCalledWith('/api/keys/platform', { provider: 'cohere', api_key: 'typed-cohere-value' })
    expect(settingsApi.saveSecret).not.toHaveBeenCalled()
  })

  it('offers Reset on a row set here, and none on a row the environment holds', async () => {
    setWorld()
    await openModels(true)
    const here = await part('install-row-orchestrator_llm-max_tokens')
    expect(here.getByTestId('source-chip-set_here')).toBeInTheDocument()
    await act(async () => { fireEvent.click(here.getByRole('button', { name: 'Reset Max tokens' })) })
    expect(settingsApi.resetSetting).toHaveBeenCalledWith('orchestrator_llm', 'max_tokens')
    const held = await part('install-row-system_llm-temperature')
    expect(held.getByTestId('source-chip-environment')).toBeInTheDocument()
    expect(held.getByTestId('setting-row-locked')).toHaveTextContent(LOCKED_BY_ENVIRONMENT)
    expect(held.queryByRole('button', { name: 'Reset Temperature' })).toBeNull()
  })

  it('asks before leaving the section with an unsaved install row', async () => {
    setWorld()
    await openModels(true, false, <a href="/settings/socials">Socials</a>)
    const auto = await part('install-card-orchestrator_llm')
    fireEvent.change(auto.getByLabelText('Temperature'), { target: { value: '0.9' } })
    fireEvent.click(screen.getByText('Socials'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
  })

  it('a failed read of the install’s rows fails only those cards, with Retry', async () => {
    setWorld()
    settingsApi.getSettingsByCategory.mockRejectedValue(new Error('down'))
    await openModels(true)
    const failed = await part('install-rows-failed')
    expect(failed.getByRole('button', { name: 'Retry' })).toBeInTheDocument()
    expect(screen.getByTestId('provider-cards')).toBeInTheDocument()
    expect(screen.getByTestId('install-keys-card')).toBeInTheDocument()
    expect(screen.queryByTestId('install-card-orchestrator_llm')).toBeNull()
    fireEvent.click(failed.getByRole('button', { name: 'Retry' }))
    await waitFor(() => expect(settingsApi.getSettingsByCategory).toHaveBeenCalledTimes(2))
  })

  it('under the install’s lock without the facts, every install key reads the lock’s own sentence', async () => {
    const lock = { ...UNLOCKED_MODEL_POLICY, locked: true, provider: 'own_server', provider_label: OWN_SERVER_LABEL, host: 'http://gpu.example:8000' }
    setWorld({ policy: lock })
    await openModels(true)
    for (const slug of ['openai', 'anthropic']) {
      const key = await part(`install-key-${slug}`)
      expect(key.getByTestId('setting-row-locked')).toHaveTextContent(modelPolicyNoticeText(lock))
      expect(key.queryByRole('button', { name: 'Replace' })).toBeNull()
      expect(key.queryByTestId('new-secret-form')).toBeNull()
    }
  })

  it('draws a locked install key with the server’s reason, and still draws it', async () => {
    setWorld({ policy: policy({ install_keys: KEPT_REASON }) })
    await openModels(true)
    const openai = await part('install-key-openai')
    expect(openai.getByTestId('setting-row-locked')).toHaveTextContent(KEPT_REASON)
    expect(openai.queryByRole('button', { name: 'Replace' })).toBeNull()
  })
})

async function save() {
  await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
}

describe('Settings → Models, the install’s rows as Save sends them (D24)', () => {
  it('a row typed back to the value it shows, while it is not set here, is sent as set here; untouched rows are not', async () => {
    setWorld()
    await openModels(true)
    const auto = await part('install-card-orchestrator_llm')
    fireEvent.change(auto.getByLabelText('Temperature'), { target: { value: '' } })
    fireEvent.change(auto.getByLabelText('Temperature'), { target: { value: '0.7' } })
    expect(saveBar()).not.toBeNull()
    await save()
    expect(settingsApi.bulkUpdateSettings).toHaveBeenCalledOnce()
    expect(settingsApi.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 13, value: '0.7', set_here: true }])
  })

  it('a tier’s model is picked, not typed, and the pick sends its provider and model rows together', async () => {
    setWorld()
    await openModels(true)
    const auto = await part('install-card-orchestrator_llm')
    expect(auto.queryAllByRole('combobox')).toHaveLength(0)
    expect(auto.queryAllByRole('textbox')).toHaveLength(0)
    expect(auto.getByRole('button', { name: 'Pick Model' })).toHaveAttribute('data-purpose', 'auto')
    const system = await part('install-card-system_llm')
    expect(system.getByRole('button', { name: 'Pick Model' })).toHaveAttribute('data-purpose', 'list')
    fireEvent.click(auto.getByRole('button', { name: 'Pick Model' }))
    await save()
    expect(settingsApi.bulkUpdateSettings).toHaveBeenCalledWith([
      { id: 11, value: 'openai', set_here: true },
      { id: 12, value: 'model-new', set_here: true },
    ])
  })

  it('says how many Auto agents moved with a new platform default for Auto', async () => {
    setWorld()
    await openModels(true)
    settingsApi.bulkUpdateSettings.mockResolvedValue({ message: 'ok', settings: [], auto_models: { moved: 2 } })
    const auto = await part('install-card-orchestrator_llm')
    fireEvent.click(auto.getByRole('button', { name: 'Pick Model' }))
    await save()
    expect(toast.success).toHaveBeenCalledWith(autoModelsMoved(2))
  })

  it('Reset on a tier’s model set here resets its model row, then its provider row', async () => {
    setWorld({}, withRow(INSTALL_ROWS, 'orchestrator_llm', 'model', { value: 'model-x', source: 'here' }))
    await openModels(true)
    const model = await part('install-row-orchestrator_llm-model')
    await act(async () => { fireEvent.click(model.getByRole('button', { name: 'Reset Model' })) })
    expect(settingsApi.resetSetting.mock.calls).toEqual([['orchestrator_llm', 'model'], ['orchestrator_llm', 'provider']])
  })

  it('draws no top-p or penalty row, and never sends one', async () => {
    const extra = [
      row(24, 'system_llm', 'top_p', '0.9', '1', { label: 'Top P', valueType: 'float' }),
      row(25, 'system_llm', 'frequency_penalty', '0.5', '0', { label: 'Frequency penalty', valueType: 'float' }),
    ]
    setWorld({}, withRows(INSTALL_ROWS, 'system_llm', extra))
    await openModels(true)
    const system = await part('install-card-system_llm')
    expect(system.queryByText('Top P')).toBeNull()
    expect(system.queryByText('Frequency penalty')).toBeNull()
    expect(screen.queryByTestId('install-row-system_llm-top_p')).toBeNull()
    expect(screen.queryByTestId('install-row-system_llm-frequency_penalty')).toBeNull()
    fireEvent.click(system.getByRole('button', { name: 'Pick Model' }))
    await save()
    const sent = settingsApi.bulkUpdateSettings.mock.calls[0][0] as { id: number }[]
    expect(sent.map((update) => update.id)).toEqual([21, 22])
  })
})

describe('Settings → Models, the embeddings provider', () => {
  const OPTIONS = { options: ['openai', 'bedrock', 'own_server'] }

  function optionTexts(select: HTMLElement): string[] {
    return Array.from((select as HTMLSelectElement).options).map((option) => option.textContent ?? '')
  }

  it('offers the server’s choices, your own model server by its name', async () => {
    setWorld({}, withRow(INSTALL_ROWS, 'embeddings', 'provider', { validation_rules: OPTIONS }))
    await openModels(true)
    const provider = await part('install-row-embeddings-provider')
    expect(optionTexts(provider.getByRole('combobox'))).toEqual(['openai', 'bedrock', OWN_SERVER_LABEL])
  })

  it('keeps a stored choice the list no longer has', async () => {
    setWorld({}, withRow(INSTALL_ROWS, 'embeddings', 'provider', { value: 'cohere', validation_rules: OPTIONS }))
    await openModels(true)
    const provider = await part('install-row-embeddings-provider')
    expect(optionTexts(provider.getByRole('combobox'))).toEqual(['cohere', 'openai', 'bedrock', OWN_SERVER_LABEL])
  })

  it('reads your own model server by its name when it is the stored choice', async () => {
    setWorld({}, withRow(INSTALL_ROWS, 'embeddings', 'provider', { value: 'own_server', validation_rules: OPTIONS }))
    await openModels(true)
    const provider = await part('install-row-embeddings-provider')
    expect(provider.getByRole('combobox')).toHaveValue('own_server')
    expect(provider.getByRole('option', { name: OWN_SERVER_LABEL })).toBeInTheDocument()
  })
})

describe('Settings → Models, the operator’s other cards', () => {
  it('marks each card as the whole install’s', async () => {
    setWorld()
    await openModels(true)
    const embeddings = await part('install-card-embeddings')
    expect(embeddings.getByTestId('install-chip')).toBeInTheDocument()
  })

  it('says the lists were never updated, and updates one provider’s list', async () => {
    summary.current = { ...answer([], null), syncable: ['anthropic'], provider_labels: { anthropic: 'Anthropic' } }
    setWorld()
    api.post.mockResolvedValue({})
    await openModels(true)
    const anthropic = await part('model-list-anthropic')
    await act(async () => { fireEvent.click(anthropic.getByRole('button', { name: 'Update the list for Anthropic' })) })
    expect(api.post).toHaveBeenCalledWith('/api/marketplace/llm/sync/anthropic')
    expect(screen.getByTestId('model-list-all')).toHaveTextContent(LIST_NEVER_UPDATED)
    expect(screen.getByTestId('models-last-updated')).toHaveTextContent(LIST_NEVER_UPDATED)
  })

  it('draws the install’s Azure deployments in their own card', async () => {
    setWorld()
    await openModels(true)
    const azure = await part('install-azure-card')
    expect(azure.getByTestId('azure-install')).toBeInTheDocument()
  })

  it('draws every provider that may hold an install key, and saves one to the install’s key route', async () => {
    setWorld()
    api.put.mockResolvedValue({})
    await openModels(true)
    expect(await screen.findByTestId('install-key-openai')).toBeInTheDocument()
    const anthropic = await part('install-key-anthropic')
    fireEvent.change(anthropic.getByLabelText('New value for Anthropic'), { target: { value: 'typed-anthropic-value' } })
    await act(async () => { fireEvent.click(anthropic.getByRole('button', { name: 'Save key' })) })
    expect(api.put).toHaveBeenCalledWith('/api/keys/platform', { provider: 'anthropic', api_key: 'typed-anthropic-value' })
  })
})

describe('Settings → Models, removing an install key', () => {
  it('says beside a set key which workspaces lose the provider when it is removed, and nothing on a key not set', async () => {
    setWorld()
    await openModels(true)
    const openai = await part('install-key-openai')
    expect(openai.getByText(/every workspace that has no key of its own for it/)).toBeInTheDocument()
    const anthropic = await part('install-key-anthropic')
    expect(anthropic.queryByText(/every workspace that has no key of its own for it/)).toBeNull()
  })

  it('asks before removing a set key, and the question says which workspaces lose the provider', async () => {
    setWorld()
    await openModels(true)
    const openai = await part('install-key-openai')
    fireEvent.click(openai.getByRole('button', { name: 'Remove' }))
    const question = within(screen.getByTestId('remove-secret-confirm'))
    expect(question.getByTestId('remove-secret-warning')).toHaveTextContent(
      'Removing it takes this provider away from every workspace that has no key of its own for it.',
    )
    expect(api.delete).not.toHaveBeenCalled()
  })
})

describe('Settings → Models, the tiers under the install’s model lock', () => {
  const FIXED = 'The operator has fixed this install’s embedding model.'
  const LOCK: ModelPolicy = { ...policy({ embeddings: FIXED }), locked: true, provider: 'openai', embedding_model: 'fake-embed-locked' }
  const ROWS = withRows(INSTALL_ROWS, 'embeddings', [row(33, 'embeddings', 'model', 'fake-embed-other', 'fake-embed-other', { label: 'Embeddings model' })])

  it('holds the embeddings provider and model at the lock’s, locked with the reason, and says so on every tier', async () => {
    setWorld({ policy: LOCK }, ROWS)
    await openModels(true)
    for (const key of ['provider', 'model']) {
      const locked = await part(`install-row-embeddings-${key}`)
      expect(locked.getByTestId('setting-row-locked')).toHaveTextContent(FIXED)
      expect(locked.queryByRole('textbox')).toBeNull()
      expect(locked.queryByRole('combobox')).toBeNull()
    }
    expect((await part('install-row-embeddings-provider')).getByTestId('setting-row-value')).toHaveTextContent('openai')
    expect((await part('install-row-embeddings-model')).getByTestId('setting-row-value')).toHaveTextContent('fake-embed-locked')
    for (const tier of ['orchestrator_llm', 'system_llm', 'embeddings']) {
      expect((await part(`install-card-${tier}`)).getByTestId('model-policy-locked-notice')).toHaveTextContent(modelPolicyNoticeText(LOCK))
    }
  })

  it('leaves the embeddings provider and model free, with no notice, when the install is not locked', async () => {
    setWorld({}, ROWS)
    await openModels(true)
    const model = await part('install-row-embeddings-model')
    expect(model.getByRole('textbox')).toHaveValue('fake-embed-other')
    expect(model.queryByTestId('setting-row-locked')).toBeNull()
    expect((await part('install-card-embeddings')).queryByTestId('model-policy-locked-notice')).toBeNull()
  })
})

describe('Settings → Models, typing while a save is out', () => {
  it('keeps a value typed into an install row during the save, unsaved, and clears only what was sent', async () => {
    setWorld()
    let finish: () => void = () => undefined
    settingsApi.bulkUpdateSettings.mockReturnValue(new Promise((resolve) => { finish = () => resolve({ message: 'ok', settings: [] }) }))
    await openModels(true)
    const auto = await part('install-card-orchestrator_llm')
    fireEvent.change(auto.getByLabelText('Temperature'), { target: { value: '0.9' } })
    await save()
    fireEvent.change(auto.getByLabelText('Temperature'), { target: { value: '0.5' } })
    await act(async () => { finish() })
    await waitFor(() => expect(settingsApi.bulkUpdateSettings).toHaveBeenCalledWith([{ id: 13, value: '0.9', set_here: true }]))
    expect((auto.getByLabelText('Temperature') as HTMLInputElement).value).toBe('0.5')
    expect(saveBar()).not.toBeNull()
  })
})
