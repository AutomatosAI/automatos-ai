/**
 * PRD-315 Wave 1, package 1 — nothing was lost when Settings → Models was folded: the list of every control on the
 * page, card by card, with the cards to open to reach it. Each control is out of reach while its card is closed and
 * in reach once it is opened, and the list names every card the page draws, so a card added later must be listed too.
 *
 * Drawn for real over an apiClient double (page-world.ts), for the person who runs the install and owns the
 * workspace: they see every card. The model field and the dialog that names your own server's models are stand-ins,
 * each with its own tests. A key that is saved is behind Replace; the check of a key is there once one is saved.
 */
import { cleanup, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn(), request: vi.fn() }))
const policyApi = vi.hoisted(() => ({ fetchModelPolicyResult: vi.fn() }))
const settingsApi = vi.hoisted(() => ({
  getSettingsByCategory: vi.fn(), bulkUpdateSettings: vi.fn(), resetSettingsToDefaults: vi.fn(), resetSetting: vi.fn(),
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
vi.mock('@/components/models/model-field', () => ({
  ModelField: ({ label }: { label: string }) => <button type="button">{`Pick ${label}`}</button>,
}))
vi.mock('@/components/models/model-popup', () => ({ ModelPopup: () => null }))
vi.mock('@/components/settings/own-server/own-server-models-dialog', () => ({
  OwnServerModelsDialog: () => <button type="button">Name its models</button>,
}))
vi.mock('@/components/settings/WhereCallsGoCard', () => ({ WhereCallsGoCard: () => null }))
vi.mock('@/components/workspace-provider', () => {
  const read = () => ({ workspace: { id: 'w1', role: 'owner' }, isLoading: false })
  return { useWorkspace: read, useWorkspaceOptional: read }
})
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/models',
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn() } }))

import { SEARCH_MODELS } from '@/components/models/model-copy'
import { INSTALL_DEPLOYMENTS, NAME_A_DEPLOYMENT } from '@/components/settings/models/azure/deployment-copy'
import { ADD_MODELS, LIMIT_TITLE, removeFromList } from '@/components/settings/models/limit/limit-copy'
import { ALL_MODELS_TITLE } from '@/components/settings/models/models-copy'
import { OWN_SERVER_LABEL } from '@/components/settings/own-server/own-server-types'
import { REMOVE, REPLACE, SAVE_KEY, newValueLabel } from '@/components/settings/parts/parts-copy'
import { FOR_THE_WHOLE_INSTALL } from '@/components/shared/fold/fold-copy'
import { resetProviderRegistryCache } from '@/hooks/use-provider-registry'
import {
  ADD_A_PROVIDER, ALL_LISTS_LABEL, API_KEY_LABEL, COHERE_KEY_LABEL, DEFAULT_LABEL, INSTALL_AREA_LABELS,
  INSTALL_KEYS_TITLE, MODEL_LISTS_TITLE, OWN_KEY_LABEL, SAVE_ADDRESS, TEST_KEY, TIER_MODEL_LABEL, WORKSPACE_ID_LABEL,
  updateListFor,
} from '../copy'
import { openModels, policy, renderModels } from './models-world'
import { LIMIT_ON_READ, PLAIN_ROWS, PROVIDERS, cardTitles, inReach, pageDrawn, press, registerRows, routePage } from './page-world'

type Find = () => HTMLElement | null

interface CardControls {
  readonly card: string
  /** The cards to open to reach it, the outermost first. */
  readonly opens: readonly string[]
  /** What each control is for, and how it is found, in reach or not. */
  readonly controls: Readonly<Record<string, Find>>
}

/** The parts of one provider's card. */
function provider(slug: string) {
  const inside = () => {
    const block = screen.getAllByTestId('provider-block').find((element) => element.dataset.provider === slug)
    if (!block) throw new Error(`no card for ${slug}`)
    return within(block)
  }
  const saved = {
    'replace its key': () => within(inside().getByTestId('workspace-key')).queryByText(REPLACE),
    'remove its key': () => within(inside().getByTestId('workspace-key')).queryByText(REMOVE),
    'Key check': () => within(inside().getByTestId('key-check')).queryByText(TEST_KEY),
  }
  const notSaved = {
    'the box for its key': () => inside().queryByLabelText(newValueLabel(API_KEY_LABEL)),
    'save its key': () => within(inside().getByTestId('workspace-key')).queryByText(SAVE_KEY),
  }
  return {
    saved,
    notSaved,
    ownKey: { 'Use my key': () => inside().queryByLabelText(OWN_KEY_LABEL) },
    field: (label: string): Find => () => inside().queryByLabelText(label),
    button: (text: string): Find => () => inside().queryByText(text),
  }
}

/** A control in one of the other cards, by its label or by its words. */
const labelled = (card: string, label: string): Find => () => within(screen.getByTestId(card)).queryByLabelText(label)
const worded = (card: string, text: string): Find => () => within(screen.getByTestId(card)).queryByText(text)

/** The rows the settings register gives an install card, found by their own labels. */
function rowsOf(card: string, category: string, wanted: (key: string) => boolean): Readonly<Record<string, Find>> {
  return Object.fromEntries(PLAIN_ROWS
    .filter((entry) => entry.category === category && wanted(entry.key))
    .map((entry) => [entry.label, labelled(card, entry.label)]))
}

const inModelField = (key: string) => key === 'model' || key === 'provider'
const isRerank = (key: string) => key.startsWith('rerank_')

const anthropic = provider('anthropic')
const azure = provider('azure')
const ownServer = provider('own_server')
const openai = provider('openai')
const bedrock = provider('bedrock')

const WORKSPACE_CARDS: readonly CardControls[] = [
  {
    card: 'Anthropic',
    opens: ['Anthropic'],
    controls: { ...anthropic.saved, ...anthropic.ownKey, 'the workspace its key bills': anthropic.field(WORKSPACE_ID_LABEL) },
  },
  {
    card: 'Azure OpenAI',
    opens: ['Azure OpenAI'],
    controls: {
      ...azure.saved, ...azure.ownKey, 'its endpoint': azure.field('Endpoint'),
      'name a deployment': azure.button(NAME_A_DEPLOYMENT),
    },
  },
  {
    card: OWN_SERVER_LABEL,
    opens: [OWN_SERVER_LABEL],
    controls: {
      ...ownServer.saved, ...ownServer.ownKey, 'its address': ownServer.field('Address'),
      'save its address': ownServer.button(SAVE_ADDRESS), 'its models': ownServer.button('Name its models'),
    },
  },
  { card: 'OpenAI', opens: [ADD_A_PROVIDER, 'OpenAI'], controls: { ...openai.notSaved, ...openai.ownKey } },
  {
    card: 'Amazon Bedrock',
    opens: [ADD_A_PROVIDER, 'Amazon Bedrock'],
    controls: { ...bedrock.notSaved, ...bedrock.ownKey, 'its region': bedrock.field('Region (optional)') },
  },
  {
    card: LIMIT_TITLE,
    opens: [LIMIT_TITLE],
    controls: {
      'the limit’s switch': labelled('model-limit', LIMIT_TITLE),
      'take a model off the list': labelled('model-limit', removeFromList('Claude Sonnet', 'Anthropic')),
      'add models to the list': worded('model-limit', ADD_MODELS),
    },
  },
  { card: ALL_MODELS_TITLE, opens: [ALL_MODELS_TITLE], controls: { 'search the models': labelled('all-models', SEARCH_MODELS) } },
]

const tier = (category: 'orchestrator_llm' | 'system_llm'): CardControls => {
  const card = `install-card-${category}`
  return {
    card: INSTALL_AREA_LABELS[category],
    opens: [FOR_THE_WHOLE_INSTALL, INSTALL_AREA_LABELS[category]],
    controls: { 'its model': worded(card, `Pick ${TIER_MODEL_LABEL}`), ...rowsOf(card, category, (key) => !inModelField(key)) },
  }
}

const INSTALL_CARDS: readonly CardControls[] = [
  tier('orchestrator_llm'),
  tier('system_llm'),
  {
    card: INSTALL_AREA_LABELS.embeddings,
    opens: [FOR_THE_WHOLE_INSTALL, INSTALL_AREA_LABELS.embeddings],
    controls: rowsOf('install-card-embeddings', 'embeddings', (key) => !isRerank(key)),
  },
  {
    card: INSTALL_AREA_LABELS.reranking,
    opens: [FOR_THE_WHOLE_INSTALL, INSTALL_AREA_LABELS.reranking],
    controls: {
      ...rowsOf('install-card-reranking', 'embeddings', isRerank),
      'the box for the Cohere key': labelled('install-card-reranking', newValueLabel(COHERE_KEY_LABEL)),
    },
  },
  {
    card: INSTALL_KEYS_TITLE,
    opens: [FOR_THE_WHOLE_INSTALL, INSTALL_KEYS_TITLE],
    controls: {
      'replace a key the install holds': worded('install-key-anthropic', REPLACE),
      ...Object.fromEntries(['OpenAI', 'Azure OpenAI', OWN_SERVER_LABEL, 'Amazon Bedrock']
        .map((label) => [`the box for the key for ${label}`, labelled('install-keys-card', newValueLabel(label))])),
    },
  },
  {
    card: MODEL_LISTS_TITLE,
    opens: [FOR_THE_WHOLE_INSTALL, MODEL_LISTS_TITLE],
    controls: {
      'update every list': labelled('model-lists-card', updateListFor(ALL_LISTS_LABEL)),
      'update one provider’s list': labelled('model-lists-card', updateListFor('Anthropic')),
    },
  },
  {
    card: INSTALL_DEPLOYMENTS,
    opens: [FOR_THE_WHOLE_INSTALL, INSTALL_DEPLOYMENTS],
    controls: { 'name a deployment for the install': worded('install-azure-card', NAME_A_DEPLOYMENT) },
  },
]

const CARDS = [...WORKSPACE_CARDS, ...INSTALL_CARDS]

/** The names of the controls that can be used now. */
function reachable(controls: CardControls['controls']): string[] {
  return Object.keys(controls).filter((name) => inReach(controls[name]()))
}

beforeEach(() => {
  window.localStorage.clear()
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
  resetProviderRegistryCache()
  Object.values(api).forEach((fn) => fn.mockReset())
  registry.current = PROVIDERS
  routePage(api.get, { limit: LIMIT_ON_READ })
  policyApi.fetchModelPolicyResult.mockReset().mockResolvedValue({ policy: policy(), ok: true })
  settingsApi.getSettingsByCategory.mockReset().mockResolvedValue(registerRows())
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('Settings → Models, every control', () => {
  it('the default model is in reach with every card closed', async () => {
    renderModels(true)
    await pageDrawn(true)
    expect(inReach(await screen.findByText(`Pick ${DEFAULT_LABEL}`))).toBe(true)
  })

  it.each(CARDS)('$card: each of its controls is in reach once its card is opened, and not before', async ({ opens, controls }) => {
    renderModels(true)
    await pageDrawn(true)
    expect(reachable(controls)).toEqual([])
    opens.slice(0, -1).forEach(press)
    expect(reachable(controls)).toEqual([])
    press(opens[opens.length - 1])
    await waitFor(() => expect(reachable(controls)).toEqual(Object.keys(controls)), { timeout: 3000 })
  })

  it('the list names every card the page draws', async () => {
    await openModels(true)
    await pageDrawn(true)
    const listed = new Set(CARDS.flatMap(({ opens }) => opens))
    expect([...cardTitles()].sort()).toEqual([...listed].sort())
  })
})
