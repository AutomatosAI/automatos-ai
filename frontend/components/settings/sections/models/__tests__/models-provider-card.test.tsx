/**
 * PRD-293 US-405, US-210, US-216, PRD-285 — one provider's card on Settings → Models: the line under its name
 * (how many models, who pays, the key's state; why it cannot be called; the saved address; Bedrock's region); the
 * key's check with Test; which key the calls go out on; each lock on its own control (a switch that is on stays
 * free to go off, Test locked with the workspace keys, the install's lock on your own server or Bedrock, and the
 * lock's own sentence when the server sends no facts); the fields a key carries (Azure's endpoint kept or edited
 * on Replace, an organization key's workspace, your own server's address saved alone, or with the key typed
 * above it, never in place of a saved key); Azure's deployments; and
 * what a key write said (a first key failing its check, a replace or a removal that half worked) staying on screen
 * once the keys are read again.
 */
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn(), request: vi.fn() }))
const policyApi = vi.hoisted(() => ({ fetchModelPolicyResult: vi.fn() }))
const settingsApi = vi.hoisted(() => ({
  getSettingsByCategory: vi.fn(), bulkUpdateSettings: vi.fn(), resetSettingsToDefaults: vi.fn(), resetSetting: vi.fn(),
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
vi.mock('@/components/models/model-field', () => ({ ModelField: () => null }))
vi.mock('@/components/settings/models/use-models-summary', () => ({
  useModelsSummary: () => ({ answer: summary.current, loading: false, failed: false, retry: () => undefined }),
}))
vi.mock('@/components/settings/models/all-models-section', () => ({ AllModelsSection: () => null }))
vi.mock('@/components/settings/models/agents/cannot-run-section', () => ({ CannotRunSection: () => null }))
vi.mock('@/components/settings/models/agents/key-follow-up-dialog', () => ({ KeyFollowUpDialog: () => null }))
vi.mock('@/components/settings/models/azure/azure-deployments', () => ({
  AzureDeployments: (props: { scope: string; writable: boolean; notice?: string | null }) => (
    <div data-testid={`azure-${props.scope}`} data-writable={String(props.writable)} data-notice={props.notice ?? ''} />
  ),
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
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { id: 'w1' } }) }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/models',
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn() } }))

import { NO_KEY, answer, group } from '@/components/models/__tests__/model-fixtures'
import type { ProviderGroupInfo } from '@/components/models/model-types'
import { NO_KEY_YET } from '@/components/models/reason-words'
import type { ApiKeyOut } from '@/components/settings/api-keys-types'
import { NOT_ON_OWN_KEY } from '@/components/settings/models/azure/deployment-copy'
import { OWN_SERVER_LABEL } from '@/components/settings/own-server/own-server-types'
import type { ProviderRegistry } from '@/hooks/use-provider-registry'
import { UNLOCKED_MODEL_POLICY, modelPolicyNoticeText } from '@/lib/api/model-policy'
import type { ModelPolicy } from '@/lib/api/model-policy'
import {
  ADDRESS_NEEDS_THE_KEY, KEY_STATE_WORDS, TESTING_KEY, TEST_KEY, USING_WORDS, addressLine, newAddressRefused, regionLine,
} from '../copy'
import { factsLine } from '../provider-facts'
import { KEPT_REASON, openModels, policy, refusal, routeReads, savedKey, spec } from './models-world'
import type { World } from './models-world'

const BYOK_PATH = '/api/workspaces/current/byok-preferences'
const ENDPOINT = 'https://resource-one.example.com'
const OTHER_ENDPOINT = 'https://resource-two.example.com'
const SERVER = 'http://gpu.example:8000/v1'
const GUARDED = 'Must be a public https:// address.'

const PROVIDERS: ProviderRegistry = {
  edition: 'local',
  providers: [
    spec('openai', 'OpenAI'),
    spec('anthropic', 'Anthropic', { workspace_id_placeholder: 'wrkspc_…' }),
    spec('azure', 'Azure OpenAI', { endpoint_placeholder: 'https://your-resource.openai.azure.com', endpoint_note: GUARDED }),
    spec('own_server', OWN_SERVER_LABEL, { kind: 'own', key_optional: true, endpoint_placeholder: 'http://host:port/v1' }),
    spec('bedrock', 'Amazon Bedrock', { endpoint_placeholder: 'eu-west-1', endpoint_form: 'aws_region' }),
  ],
}

function setWorld(world: World = {}, groups: ProviderGroupInfo[] | null = null) {
  summary.current = groups ? answer([], groups) : null
  routeReads(api.get, world)
  policyApi.fetchModelPolicyResult.mockResolvedValue({ policy: world.policy ?? policy(), ok: true })
}

function keyWith(id: number, provider: string, over: Partial<ApiKeyOut>): ApiKeyOut {
  return { ...savedKey(id, provider), ...over }
}

function locked(over: Partial<ModelPolicy>): ModelPolicy {
  return { ...UNLOCKED_MODEL_POLICY, locked: true, ...over }
}

async function providerCard(slug: string) {
  const blocks = await screen.findAllByTestId('provider-block')
  const block = blocks.find((element) => element.dataset.provider === slug)
  if (!block) throw new Error(`no card for ${slug}`)
  return within(block)
}

async function saveKey(card: Awaited<ReturnType<typeof providerCard>>, value: string) {
  fireEvent.change(card.getByLabelText('New value for API key'), { target: { value } })
  await act(async () => { fireEvent.click(card.getByRole('button', { name: 'Save key' })) })
}

beforeEach(() => {
  window.localStorage.clear()
  Object.values(api).forEach((fn) => fn.mockReset())
  Object.values(settingsApi).forEach((fn) => fn.mockReset())
  policyApi.fetchModelPolicyResult.mockReset()
  registry.current = PROVIDERS
  summary.current = null
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('a provider’s card, the line under its name', () => {
  it('says how many models, who pays and the key’s state; why it cannot be called; the address; the region', async () => {
    const openai = group({ provider: 'openai', label: 'OpenAI', model_count: 2, who_pays: 'own_key', key_state: 'works' })
    const anthropic = group({ provider: 'anthropic', label: 'Anthropic', callable: false, reason: NO_KEY, key_state: null })
    const bedrock = group({ provider: 'bedrock', label: 'Amazon Bedrock', region: 'eu-west-1' })
    setWorld({ keys: [keyWith(7, 'azure', { base_url: ENDPOINT })] }, [openai, anthropic, bedrock])
    await openModels(false)
    expect((await providerCard('openai')).getByTestId('provider-facts')).toHaveTextContent(factsLine(openai) as string)
    expect((await providerCard('anthropic')).getByTestId('provider-not-callable')).toHaveTextContent(NO_KEY_YET)
    expect((await providerCard('azure')).getByTestId('key-address')).toHaveTextContent(addressLine('Endpoint', ENDPOINT))
    expect((await providerCard('bedrock')).getByTestId('bedrock-region')).toHaveTextContent(regionLine('eu-west-1'))
    expect((await providerCard('openai')).queryByTestId('bedrock-region')).toBeNull()
  })

  it('shows only the saved Bedrock key region when both key and server regions exist, as optional text', async () => {
    const bedrock = group({ provider: 'bedrock', label: 'Amazon Bedrock', region: 'us-east-1' })
    setWorld({ keys: [keyWith(11, 'bedrock', { base_url: 'eu-west-1' })] }, [bedrock])
    await openModels(false)
    const card = await providerCard('bedrock')
    expect(card.getByTestId('key-address')).toHaveTextContent(addressLine('Region', 'eu-west-1'))
    expect(card.queryByTestId('bedrock-region')).toBeNull()
    const input = card.getByLabelText('Region (optional)')
    expect(input).toHaveAttribute('type', 'text')
  })
})

describe('a provider’s card, the key in use and its check', () => {
  it('marks a key that failed its check as inactive, never in use, with the provider’s state', async () => {
    const refused = group({ provider: 'anthropic', label: 'Anthropic', key_state: 'refused' })
    setWorld({ keys: [keyWith(7, 'anthropic', { is_active: false })], byok: { anthropic: true } }, [refused])
    await openModels(false)
    const card = await providerCard('anthropic')
    expect(card.getByTestId('key-inactive')).toBeInTheDocument()
    expect(card.getByTestId('key-check')).toHaveTextContent(KEY_STATE_WORDS.refused)
    expect(card.getByTestId('key-in-use')).toHaveTextContent(USING_WORDS.none)
  })

  it('says the calls go out on the workspace’s key when it is on and works', async () => {
    setWorld({ keys: [savedKey(7, 'anthropic')], byok: { anthropic: true } })
    await openModels(false)
    const card = await providerCard('anthropic')
    expect(card.getByTestId('key-in-use')).toHaveTextContent(USING_WORDS.own)
    expect(card.queryByTestId('key-inactive')).toBeNull()
  })

  it('Test asks the provider, is held while it is out, then says the provider’s words', async () => {
    let answerTest: (value: unknown) => void = () => undefined
    api.post.mockReturnValue(new Promise((resolve) => { answerTest = resolve }))
    setWorld({ keys: [savedKey(7, 'anthropic')] })
    await openModels(false)
    const check = within((await providerCard('anthropic')).getByTestId('key-check'))
    await act(async () => { fireEvent.click(check.getByRole('button', { name: TEST_KEY })) })
    expect(api.post).toHaveBeenCalledWith('/api/keys/7/test')
    expect(check.getByRole('button', { name: TESTING_KEY })).toBeDisabled()
    await act(async () => { answerTest({ valid: true, message: 'API key is valid', provider: 'anthropic' }) })
    expect(check.getByRole('status')).toHaveTextContent('API key is valid')
    expect(check.getByRole('button', { name: TEST_KEY })).not.toBeDisabled()
  })
})

describe('a provider’s card under a lock', () => {
  it('a switch that is on stays free to go off, and only that provider is sent', async () => {
    setWorld({ keys: [savedKey(7, 'anthropic')], byok: { anthropic: true, openai: true }, policy: policy({ use_own_key: KEPT_REASON }) })
    api.put.mockResolvedValue({})
    await openModels(false)
    const own = within((await providerCard('anthropic')).getByTestId('own-key-switch'))
    expect(own.queryByTestId('setting-row-locked')).toBeNull()
    await act(async () => { fireEvent.click(own.getByRole('switch')) })
    expect(api.put).toHaveBeenCalledOnce()
    expect(api.put).toHaveBeenCalledWith(BYOK_PATH, { byok_overrides: { anthropic: false } })
  })

  it('with workspace keys kept to the install, Test is locked with the reason and the saved key can still go', async () => {
    setWorld({ keys: [savedKey(7, 'anthropic')], policy: policy({ workspace_keys: KEPT_REASON }) })
    await openModels(false)
    const card = await providerCard('anthropic')
    const check = within(card.getByTestId('key-check'))
    expect(check.getByTestId('setting-row-locked')).toHaveTextContent(KEPT_REASON)
    expect(check.getByRole('button', { name: TEST_KEY })).toBeDisabled()
    expect(card.getByTestId('locked-key-remove')).toBeInTheDocument()
  })

  it('a locked key is removed only after asking: Cancel keeps it, Remove deletes it', async () => {
    setWorld({ keys: [savedKey(7, 'anthropic')], policy: policy({ workspace_keys: KEPT_REASON }) })
    api.delete.mockResolvedValue({})
    await openModels(false)
    const row = within((await providerCard('anthropic')).getByTestId('locked-key-remove'))
    const ask = () => {
      fireEvent.click(row.getByRole('button', { name: 'Remove' }))
      return within(screen.getByTestId('remove-secret-confirm'))
    }
    fireEvent.click(ask().getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByTestId('remove-secret-confirm')).toBeNull()
    expect(api.delete).not.toHaveBeenCalled()
    const question = ask()
    await act(async () => { fireEvent.click(question.getByRole('button', { name: 'Remove' })) })
    expect(api.delete).toHaveBeenCalledWith('/api/keys/7')
    await waitFor(() => expect(screen.queryByTestId('remove-secret-confirm')).toBeNull())
  })

  it.each([
    ['with its host', SERVER],
    ['without its host', null],
  ])('the install’s lock on its own model server, %s: managed words, the lock’s sentence, no server models', async (_, host) => {
    const lock = locked({ provider: 'own_server', provider_label: OWN_SERVER_LABEL, host })
    setWorld({ keys: [savedKey(8, 'own_server')], policy: lock })
    await openModels(false)
    const card = await providerCard('own_server')
    expect(card.getByTestId('key-in-use')).toHaveTextContent(USING_WORDS.managedOwnServer)
    const key = within(card.getByTestId('workspace-key'))
    expect(key.getByTestId('setting-row-locked')).toHaveTextContent(modelPolicyNoticeText(lock))
    expect(modelPolicyNoticeText(lock)).toContain(host ? `${OWN_SERVER_LABEL} at ${host}` : OWN_SERVER_LABEL)
    expect(card.queryByTestId('server-models')).toBeNull()
  })

  it('the install’s lock on Bedrock says its calls are managed by the install, in the lock’s sentence without a name', async () => {
    const lock = locked({ provider: 'bedrock' })
    setWorld({ policy: lock })
    await openModels(false)
    const card = await providerCard('bedrock')
    expect(card.getByTestId('key-in-use')).toHaveTextContent(USING_WORDS.managed)
    const key = within(card.getByTestId('workspace-key'))
    expect(key.getByTestId('setting-row-locked')).toHaveTextContent(modelPolicyNoticeText(lock))
    expect(key.queryByTestId('new-secret-form')).toBeNull()
  })

  it('unlocked, your own server with a key offers its models; another provider never does', async () => {
    setWorld({ keys: [savedKey(8, 'own_server'), savedKey(7, 'anthropic')] })
    await openModels(false)
    expect((await providerCard('own_server')).getByTestId('server-models')).toBeInTheDocument()
    expect((await providerCard('anthropic')).queryByTestId('server-models')).toBeNull()
  })

  it('your own server offers its models only once a key or address is saved', async () => {
    setWorld()
    await openModels(false)
    expect((await providerCard('own_server')).queryByTestId('server-models')).toBeNull()
  })
})

describe('a provider’s card, the fields a key carries', () => {
  const ADDED = { ...savedKey(9, 'azure'), validation: { valid: true, message: 'ok' } }

  it('Replace keeps the saved endpoint and sends it with the new key', async () => {
    setWorld({ keys: [keyWith(7, 'azure', { base_url: ENDPOINT })] })
    api.post.mockResolvedValue(ADDED)
    api.delete.mockResolvedValue({})
    await openModels(false)
    const card = await providerCard('azure')
    fireEvent.click(card.getByRole('button', { name: 'Replace' }))
    expect(card.getByLabelText('Endpoint')).toHaveValue(ENDPOINT)
    await saveKey(card, 'typed-azure-value')
    expect(api.post).toHaveBeenCalledWith('/api/keys', { provider: 'azure', api_key: 'typed-azure-value', base_url: ENDPOINT })
    expect(api.delete).toHaveBeenCalledWith('/api/keys/7')
  })

  it('Replace sends an endpoint edited before it', async () => {
    setWorld({ keys: [keyWith(7, 'azure', { base_url: ENDPOINT })] })
    api.post.mockResolvedValue(ADDED)
    api.delete.mockResolvedValue({})
    await openModels(false)
    const card = await providerCard('azure')
    fireEvent.click(card.getByRole('button', { name: 'Replace' }))
    fireEvent.change(card.getByLabelText('Endpoint'), { target: { value: OTHER_ENDPOINT } })
    await saveKey(card, 'typed-azure-value')
    expect(api.post).toHaveBeenCalledWith('/api/keys', { provider: 'azure', api_key: 'typed-azure-value', base_url: OTHER_ENDPOINT })
  })

  it('a saved key without an endpoint leaves the field empty', async () => {
    setWorld({ keys: [savedKey(7, 'azure')] })
    await openModels(false)
    expect((await providerCard('azure')).getByLabelText('Endpoint')).toHaveValue('')
  })

  it('a new Azure key carries its endpoint, with the install’s note on what it must be', async () => {
    setWorld()
    api.post.mockResolvedValue(savedKey(9, 'azure'))
    await openModels(false)
    const card = await providerCard('azure')
    expect(card.getByTestId('key-address-field')).toHaveTextContent(GUARDED)
    fireEvent.change(card.getByLabelText('Endpoint'), { target: { value: ENDPOINT } })
    await saveKey(card, 'typed-azure-value')
    expect(api.post).toHaveBeenCalledWith('/api/keys', { provider: 'azure', api_key: 'typed-azure-value', base_url: ENDPOINT })
  })

  it('a provider at a fixed address has no endpoint field', async () => {
    setWorld()
    await openModels(false)
    const card = await providerCard('openai')
    expect(card.queryByTestId('key-address-field')).toBeNull()
    expect(card.queryByTestId('key-workspace-field')).toBeNull()
  })

  it('an organization key carries the workspace it bills', async () => {
    setWorld()
    api.post.mockResolvedValue(savedKey(9, 'anthropic'))
    await openModels(false)
    const card = await providerCard('anthropic')
    fireEvent.change(card.getByLabelText('Workspace ID'), { target: { value: ' wrkspc_billed ' } })
    await saveKey(card, 'typed-anthropic-value')
    expect(api.post).toHaveBeenCalledWith('/api/keys', {
      provider: 'anthropic', api_key: 'typed-anthropic-value', workspace_id: 'wrkspc_billed',
    })
  })

  it('your own model server’s address is saved alone, its key empty', async () => {
    setWorld()
    api.post.mockResolvedValue(savedKey(9, 'own_server'))
    await openModels(false)
    const card = await providerCard('own_server')
    fireEvent.change(card.getByLabelText('Address'), { target: { value: SERVER } })
    await act(async () => { fireEvent.click(card.getByRole('button', { name: 'Save address' })) })
    expect(api.post).toHaveBeenCalledWith('/api/keys', { provider: 'own_server', api_key: '', base_url: SERVER })
  })
})

describe('your own server’s Save address never loses a key', () => {
  const TYPED = 'typed-server-value'
  const REFUSED = { validation: { valid: false, message: 'The model server refused the key (HTTP 401).' } }
  const keyed = (id: number) => keyWith(id, 'own_server', { masked_key: 'typed...alue', base_url: SERVER })
  const typeKey = (card: Awaited<ReturnType<typeof providerCard>>) =>
    fireEvent.change(card.getByLabelText('New value for API key'), { target: { value: TYPED } })
  const saveAddress = (card: Awaited<ReturnType<typeof providerCard>>) =>
    act(async () => { fireEvent.click(card.getByRole('button', { name: 'Save address' })) })

  it('sends the key typed above it with the address', async () => {
    setWorld()
    api.post.mockResolvedValue({ ...keyed(9), validation: { valid: true, message: 'ok' } })
    await openModels(false)
    const card = await providerCard('own_server')
    typeKey(card)
    fireEvent.change(card.getByLabelText('Address'), { target: { value: SERVER } })
    await saveAddress(card)
    expect(api.post).toHaveBeenCalledOnce()
    expect(api.post).toHaveBeenCalledWith('/api/keys', { provider: 'own_server', api_key: TYPED, base_url: SERVER })
  })

  it('sends the key typed in Replace, then closes its field', async () => {
    setWorld({ keys: [keyed(7)] })
    api.post.mockResolvedValue({ ...keyed(9), validation: { valid: true, message: 'ok' } })
    api.delete.mockResolvedValue({})
    await openModels(false)
    const card = await providerCard('own_server')
    fireEvent.click(card.getByRole('button', { name: 'Replace' }))
    typeKey(card)
    await saveAddress(card)
    expect(api.post).toHaveBeenCalledWith('/api/keys', { provider: 'own_server', api_key: TYPED, base_url: SERVER })
    expect(api.delete).toHaveBeenCalledWith('/api/keys/7')
    expect(card.queryByTestId('new-secret-form')).toBeNull()
  })

  it.each([
    ['nothing typed', false],
    ['a typed key cancelled', true],
  ])('with a key saved and %s, sends nothing and says to type the key again', async (_, cancelled) => {
    setWorld({ keys: [keyed(7)] })
    await openModels(false)
    const card = await providerCard('own_server')
    if (cancelled) {
      fireEvent.click(card.getByRole('button', { name: 'Replace' }))
      typeKey(card)
      fireEvent.click(card.getByRole('button', { name: 'Cancel' }))
    }
    await saveAddress(card)
    expect(api.post).not.toHaveBeenCalled()
    expect(api.delete).not.toHaveBeenCalled()
    expect(within(card.getByTestId('key-address-field')).getByRole('alert')).toHaveTextContent(ADDRESS_NEEDS_THE_KEY)
  })

  it('an address saved with no key can still be changed alone, and a refusal says no key was sent', async () => {
    setWorld({ keys: [keyWith(7, 'own_server', { base_url: SERVER })] })
    api.post.mockResolvedValue({ ...keyWith(9, 'own_server', {}), ...REFUSED })
    api.delete.mockResolvedValue({})
    await openModels(false)
    const card = await providerCard('own_server')
    await saveAddress(card)
    expect(api.post).toHaveBeenCalledWith('/api/keys', { provider: 'own_server', api_key: '', base_url: SERVER })
    expect(within(card.getByTestId('key-address-field')).getByRole('alert'))
      .toHaveTextContent(newAddressRefused(REFUSED.validation.message))
  })
})

describe('a provider’s card, Azure’s deployments for this workspace', () => {
  const azure = (whoPays: string) => group({ provider: 'azure', label: 'Azure OpenAI', who_pays: whoPays })

  it('are listed without actions, with why, while the workspace is not on its own Azure key', async () => {
    setWorld({}, [azure('install_key')])
    await openModels(false)
    const list = (await providerCard('azure')).getByTestId('azure-workspace')
    expect(list).toHaveAttribute('data-writable', 'false')
    expect(list).toHaveAttribute('data-notice', NOT_ON_OWN_KEY)
  })

  it('are named and changed on the workspace’s own Azure key', async () => {
    setWorld({}, [azure('own_key')])
    await openModels(false)
    const list = (await providerCard('azure')).getByTestId('azure-workspace')
    expect(list).toHaveAttribute('data-writable', 'true')
    expect(list).toHaveAttribute('data-notice', '')
  })

  it('say the lock’s reason when workspace keys are kept to the install', async () => {
    setWorld({ policy: policy({ workspace_keys: KEPT_REASON }) }, [azure('own_key')])
    await openModels(false)
    const list = (await providerCard('azure')).getByTestId('azure-workspace')
    expect(list).toHaveAttribute('data-writable', 'false')
    expect(list).toHaveAttribute('data-notice', KEPT_REASON)
  })

  it('are not drawn for a person who reads the section only', async () => {
    setWorld({}, [azure('own_key')])
    await openModels(false, true)
    expect((await providerCard('azure')).queryByTestId('azure-workspace')).toBeNull()
  })
})

describe('a provider’s card keeps what a key write said when the keys are read again', () => {
  const failedCheck = { validation: { valid: false, message: 'Key rejected by the provider' } }

  it('a first key that fails its check: the reason stays once the stored, inactive key is read back', async () => {
    setWorld({ keys: [] })
    await openModels(false)
    const card = await providerCard('anthropic')
    routeReads(api.get, { keys: [keyWith(9, 'anthropic', { is_active: false })] })
    api.post.mockResolvedValue({ ...keyWith(9, 'anthropic', { is_active: false }), ...failedCheck })
    await saveKey(card, 'typed-fake-value')

    expect(await card.findByTestId('key-inactive')).toBeInTheDocument()
    expect(within(card.getByTestId('workspace-key')).getByRole('alert'))
      .toHaveTextContent('The key was saved but did not pass its check, so it is not used: Key rejected by the provider')
  })

  it('a replace whose old key could not be deleted: the warning stays once both keys are read back', async () => {
    setWorld({ keys: [savedKey(7, 'anthropic')] })
    await openModels(false)
    const card = await providerCard('anthropic')
    routeReads(api.get, { keys: [keyWith(9, 'anthropic', { set_by_name: 'Second Setter' }), savedKey(7, 'anthropic')] })
    api.post.mockResolvedValue({ ...keyWith(9, 'anthropic', {}), validation: { valid: true, message: 'ok' } })
    api.delete.mockRejectedValue(refusal(503, 'Service unavailable'))
    fireEvent.click(card.getByRole('button', { name: 'Replace' }))
    await saveKey(card, 'typed-fake-value')

    expect(await card.findByText(/Second Setter/)).toBeInTheDocument()
    expect(within(card.getByTestId('workspace-key')).getByRole('alert'))
      .toHaveTextContent('The new key works and is saved, but the old key could not be deleted: Service unavailable')
  })

  it('a removal that deleted one key of two: the question stays with the refusal once the other key is read back', async () => {
    setWorld({ keys: [savedKey(7, 'anthropic'), keyWith(8, 'anthropic', { set_by_name: 'Second Setter' })] })
    await openModels(false)
    const card = await providerCard('anthropic')
    routeReads(api.get, { keys: [keyWith(8, 'anthropic', { set_by_name: 'Second Setter' })] })
    api.delete.mockResolvedValueOnce({}).mockRejectedValueOnce(refusal(404, 'Key not found'))
    fireEvent.click(card.getByRole('button', { name: 'Remove' }))
    await act(async () => { fireEvent.click(within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Remove' })) })

    expect(await card.findByText(/Second Setter/)).toBeInTheDocument()
    expect(api.delete).toHaveBeenCalledWith('/api/keys/7')
    expect(api.delete).toHaveBeenCalledWith('/api/keys/8')
    expect(within(screen.getByRole('alertdialog')).getByRole('alert')).toHaveTextContent('Key not found')
  })
})
