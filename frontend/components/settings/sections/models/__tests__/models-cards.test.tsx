/**
 * PRD-315 Wave 1, package 1 — Settings → Models, folded: every card but the alarm and the default model starts
 * closed with one line saying what it holds; what a person opened is still open when they come back; a provider this
 * workspace can use now has its own card, the rest sit in "Add a provider", and a card moves only when it is closed;
 * a closed card says "Unsaved" and keeps what was typed; a link opens the cards around what it names; and the
 * install's cards are one group at the foot, drawn for the person who runs the install and for nobody else.
 *
 * Drawn for real over an apiClient double (page-world.ts). The model field and the dialogs are stand-ins.
 */
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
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

import type { ProviderGroupInfo } from '@/components/models/model-types'
import { INSTALL_DEPLOYMENTS } from '@/components/settings/models/azure/deployment-copy'
import { LIMIT_TITLE } from '@/components/settings/models/limit/limit-copy'
import { ALL_MODELS_TITLE } from '@/components/settings/models/models-copy'
import { OWN_SERVER_LABEL } from '@/components/settings/own-server/own-server-types'
import { openFoldsFor } from '@/components/shared/fold/open-folds'
import { newValueLabel } from '@/components/settings/parts/parts-copy'
import { CLOSE_ALL, FOR_THE_WHOLE_INSTALL, OPEN_ALL, UNSAVED } from '@/components/shared/fold/fold-copy'
import { settingAnchor } from '@/components/settings/shell/settings-register'
import { resetProviderRegistryCache } from '@/hooks/use-provider-registry'
import { MODELS_DEFAULT_ANCHOR, MODELS_LIMIT_ANCHOR, providerBlockAnchor } from '@/lib/settings/models-links'
import {
  ADD_A_PROVIDER, API_KEY_LABEL, DEFAULT_TITLE, INSTALL_AREA_LABELS, INSTALL_KEYS_TITLE, MODEL_LISTS_TITLE, NO_PROVIDER_YET,
  OTHER_PROVIDERS, changeIn,
} from '../copy'
import { policy, renderModels, savedKey } from './models-world'
import {
  GROUPS, KEYS, LIMIT_ON_READ, PLAIN_ROWS, PROVIDERS, cardOf, cardTitles, headerOf, inReach, isOpen, pageDrawn, press,
  registerRows, routePage, withGroup,
} from './page-world'
import type { Page } from './page-world'

const KEY_BOX = newValueLabel(API_KEY_LABEL)
const TEMPERATURE = "Auto's default: Temperature"
const INSTALL_CARD_TITLES: readonly string[] = [
  ...Object.values(INSTALL_AREA_LABELS), INSTALL_KEYS_TITLE, MODEL_LISTS_TITLE, INSTALL_DEPLOYMENTS,
]

async function drawPage({ isOperator = false, readOnly = false, ...page }: Page & { isOperator?: boolean; readOnly?: boolean } = {}) {
  routePage(api.get, page)
  const view = renderModels(isOperator, readOnly)
  await pageDrawn(isOperator)
  return view
}

/** The closed card's one line. */
function lineOf(title: string): HTMLElement {
  return within(cardOf(title)).getAllByTestId('card-summary')[0]
}

function saysUnsaved(title: string): boolean {
  return headerOf(title).textContent?.includes(UNSAVED) === true
}

/** The titles of the cards inside Add a provider, or among the workspace's own providers. */
function titlesIn(add: boolean): string[] {
  const added = screen.queryByTestId('add-provider')
  return screen.getAllByTestId('provider-block')
    .filter((block) => (added?.contains(block) ?? false) === add)
    .map((block) => block.querySelector('h2 > button')?.firstElementChild?.textContent ?? '')
}

function follow(anchor: string) {
  const target = document.getElementById(anchor)
  if (!target) throw new Error(`nothing carries #${anchor}`)
  act(() => { openFoldsFor(target) })
  return target
}

beforeEach(() => {
  window.localStorage.clear()
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
  resetProviderRegistryCache()
  Object.values(api).forEach((fn) => fn.mockReset())
  registry.current = PROVIDERS
  policyApi.fetchModelPolicyResult.mockReset().mockResolvedValue({ policy: policy(), ok: true })
  settingsApi.getSettingsByCategory.mockReset().mockResolvedValue(registerRows())
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('the page as it opens', () => {
  it('has every card closed, each saying in one line what it holds', async () => {
    await drawPage({ isOperator: true, limit: LIMIT_ON_READ })
    expect(cardTitles().filter(isOpen)).toEqual([])
    expect(lineOf('Anthropic')).toHaveTextContent('16 models · Your key · Key works')
    expect(lineOf(OWN_SERVER_LABEL)).toHaveTextContent('2 models · Your server · Key works')
    expect(lineOf(ADD_A_PROVIDER)).toHaveTextContent('OpenAI, Amazon Bedrock')
    await waitFor(() => expect(lineOf(LIMIT_TITLE)).toHaveTextContent('On, 1 model'))
    expect(lineOf(ALL_MODELS_TITLE)).toHaveTextContent('19 models from 3 providers')
    expect(lineOf(FOR_THE_WHOLE_INSTALL)).toHaveTextContent('Auto starts on model-a · 1 of 5 provider keys set')
    expect(within(screen.getByTestId('default-model')).queryByRole('button', { expanded: false })).toBeNull()
  })

  it('says each of the install’s cards in one line once the group is opened', async () => {
    await drawPage({ isOperator: true })
    press(FOR_THE_WHOLE_INSTALL)
    const { orchestrator_llm: auto, embeddings, reranking } = INSTALL_AREA_LABELS
    expect(lineOf(auto)).toHaveTextContent('openai · model-a · Temperature 0.7')
    expect(lineOf(embeddings)).toHaveTextContent('openai · model-a · Vector size 1536')
    expect(lineOf(reranking)).toHaveTextContent('On · rerank-a · No Cohere key')
    expect(lineOf(INSTALL_KEYS_TITLE)).toHaveTextContent('1 of 5 set')
    await waitFor(() => expect(lineOf(INSTALL_DEPLOYMENTS)).toHaveTextContent('None named yet'))
  })

  it('says a refused key on the closed card, among the workspace’s own providers', async () => {
    const refused = withGroup('anthropic', {
      callable: false, who_pays: null, key_state: 'refused', reason: { code: 'key_refused', message: 'The provider refused the key.' },
    })
    await drawPage({ groups: refused })
    expect(titlesIn(false)).toContain('Anthropic')
    expect(lineOf('Anthropic')).toHaveTextContent('16 models · Key refused')
    expect(lineOf('Anthropic').querySelector('.text-warning')).not.toBeNull()
  })

  it('Open all opens every card, the ones inside another card included, and Close all closes them', async () => {
    await drawPage({ isOperator: true })
    fireEvent.click(screen.getByText(OPEN_ALL))
    expect(cardTitles().filter((title) => !isOpen(title))).toEqual([])
    fireEvent.click(screen.getByText(CLOSE_ALL))
    expect(cardTitles().filter(isOpen)).toEqual([])
  })

  it('is as the person left it when they come back', async () => {
    const first = await drawPage()
    press('Anthropic')
    press(LIMIT_TITLE)
    first.unmount()
    await drawPage()
    expect(cardTitles().filter(isOpen)).toEqual(['Anthropic', LIMIT_TITLE])
  })
})

describe('Your providers and Add a provider', () => {
  it('a provider that can be used now, or has a saved key, is the workspace’s own; the rest are to add', async () => {
    await drawPage()
    expect(titlesIn(false)).toEqual(['Anthropic', 'Azure OpenAI', OWN_SERVER_LABEL])
    expect(titlesIn(true)).toEqual(['OpenAI', 'Amazon Bedrock'])
  })

  it('opening Add a provider shows no key box until a provider in it is opened', async () => {
    await drawPage()
    press(ADD_A_PROVIDER)
    expect(within(screen.getByTestId('add-provider')).getAllByLabelText(KEY_BOX).filter(inReach)).toHaveLength(0)
    press('OpenAI')
    expect(within(screen.getByTestId('add-provider')).getAllByLabelText(KEY_BOX).filter(inReach)).toHaveLength(1)
  })

  it('a provider whose first key was saved stays where it is while it is open, then moves up when it is closed', async () => {
    await drawPage()
    press(ADD_A_PROVIDER)
    press('OpenAI')
    const works: Partial<ProviderGroupInfo> = { callable: true, who_pays: 'own_key', reason: null, key_state: 'works' }
    api.post.mockImplementation(async () => {
      routePage(api.get, { keys: [...KEYS, savedKey(9, 'openai')], groups: withGroup('openai', works) })
      return { ...savedKey(9, 'openai'), validation: { valid: true, message: 'ok' } }
    })
    fireEvent.change(within(cardOf('OpenAI')).getByLabelText(KEY_BOX), { target: { value: 'typed-openai-value' } })
    await act(async () => { fireEvent.click(within(cardOf('OpenAI')).getByRole('button', { name: 'Save key' })) })
    await waitFor(() => expect(within(cardOf('OpenAI')).getByTestId('provider-facts')).toHaveTextContent('Key works'))
    expect(titlesIn(true)).toContain('OpenAI')

    headerOf('OpenAI').focus()
    press('OpenAI')
    expect(titlesIn(false)).toContain('OpenAI')
    expect(titlesIn(true)).toEqual(['Amazon Bedrock'])
    expect(document.activeElement).toBe(headerOf('OpenAI'))
  })

  it('says so when no provider works yet, with every provider under Add a provider', async () => {
    const none = GROUPS.map((entry) => ({ ...entry, callable: false, who_pays: null, key_state: null, reason: { code: 'no_key', message: 'No key.' } }))
    await drawPage({ keys: [], byok: {}, installStatus: {}, groups: none })
    expect(screen.getByTestId('no-provider-yet')).toHaveTextContent(NO_PROVIDER_YET)
    expect(titlesIn(false)).toEqual([])
    expect(titlesIn(true)).toHaveLength(5)
  })

  it('a reader is not told to add one: the same card is called Other providers', async () => {
    await drawPage({ readOnly: true })
    expect(cardTitles()).toContain(OTHER_PROVIDERS)
    expect(cardTitles()).not.toContain(ADD_A_PROVIDER)
  })
})

describe('what is typed and not saved', () => {
  it('a key: the closed card and the card around it say Unsaved, and what was typed is kept', async () => {
    await drawPage()
    press(ADD_A_PROVIDER)
    press('OpenAI')
    expect(saysUnsaved('OpenAI')).toBe(false)
    fireEvent.change(within(cardOf('OpenAI')).getByLabelText(KEY_BOX), { target: { value: 'typed-openai-value' } })
    press('OpenAI')
    expect(saysUnsaved('OpenAI')).toBe(true)
    press(ADD_A_PROVIDER)
    expect(saysUnsaved(ADD_A_PROVIDER)).toBe(true)
    press('OpenAI')
    expect(within(cardOf('OpenAI')).getByLabelText(KEY_BOX)).toHaveValue('typed-openai-value')
    fireEvent.change(within(cardOf('OpenAI')).getByLabelText(KEY_BOX), { target: { value: '' } })
    expect(saysUnsaved(ADD_A_PROVIDER)).toBe(false)
  })

  it.each([
    ['a row that waits for Save', INSTALL_AREA_LABELS.orchestrator_llm, TEMPERATURE, '0.9'],
    ['a key that saves on its own', INSTALL_KEYS_TITLE, newValueLabel('OpenAI'), 'typed-openai-value'],
  ])('%s in the install’s group: its card and the group say Unsaved, and the edit is kept', async (_, title, label, value) => {
    await drawPage({ isOperator: true })
    press(FOR_THE_WHOLE_INSTALL)
    press(title)
    fireEvent.change(within(cardOf(title)).getByLabelText(label), { target: { value } })
    press(title)
    press(FOR_THE_WHOLE_INSTALL)
    expect(saysUnsaved(title)).toBe(true)
    expect(saysUnsaved(FOR_THE_WHOLE_INSTALL)).toBe(true)
    expect((within(cardOf(title)).getByLabelText(label) as HTMLInputElement).value).toBe(value)
  })
})

describe('a link to something on the page', () => {
  it('to a provider under Add a provider opens both cards', async () => {
    await drawPage()
    const target = follow(providerBlockAnchor('openai'))
    expect(inReach(target)).toBe(true)
    expect(cardTitles().filter(isOpen)).toEqual([ADD_A_PROVIDER, 'OpenAI'])
  })

  it('to one of the workspace’s own providers, or to the limit, opens that card', async () => {
    await drawPage()
    follow(providerBlockAnchor('anthropic'))
    follow(MODELS_LIMIT_ANCHOR)
    expect(cardTitles().filter(isOpen)).toEqual(['Anthropic', LIMIT_TITLE])
  })

  it.each(PLAIN_ROWS.map((entry) => [entry.label, settingAnchor(entry.category, entry.key)]))(
    'to the setting "%s" opens the card that holds its row', async (_, anchor) => {
      await drawPage({ isOperator: true })
      const target = document.getElementById(anchor)
      expect(target).not.toBeNull()
      expect(inReach(target)).toBe(false)
      expect(inReach(follow(anchor))).toBe(true)
    },
  )
})

describe('one place to change the default model', () => {
  it('the side line says the model and links to it', async () => {
    await drawPage()
    const side = screen.getByTestId('models-auto-model')
    await waitFor(() => expect(side).toHaveTextContent('openai · model-a'))
    expect(within(side).getByRole('link', { name: changeIn(DEFAULT_TITLE) })).toHaveAttribute('href', `#${MODELS_DEFAULT_ANCHOR}`)
    expect(document.getElementById(MODELS_DEFAULT_ANCHOR)).toBe(screen.getByTestId('default-model'))
  })

  it('the platform default’s line says it is not this workspace’s own model, and links to it', async () => {
    await drawPage({ isOperator: true })
    press(FOR_THE_WHOLE_INSTALL)
    press(INSTALL_AREA_LABELS.orchestrator_llm)
    const card = within(cardOf(INSTALL_AREA_LABELS.orchestrator_llm))
    expect(card.getByRole('link', { name: DEFAULT_TITLE })).toHaveAttribute('href', `#${MODELS_DEFAULT_ANCHOR}`)
  })
})

describe('the install’s cards', () => {
  it('are one closed group at the foot of the page for the person who runs the install', async () => {
    await drawPage({ isOperator: true })
    const group = screen.getByTestId('install-group')
    expect(screen.getByTestId('all-models').compareDocumentPosition(group) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(cardTitles().slice(-INSTALL_CARD_TITLES.length - 1)).toEqual([FOR_THE_WHOLE_INSTALL, ...INSTALL_CARD_TITLES])
    INSTALL_CARD_TITLES.forEach((title) => expect(group).toContainElement(cardOf(title)))
  })

  it('are drawn for nobody else, an owner included', async () => {
    await drawPage()
    expect(screen.queryByTestId('install-group')).toBeNull()
    expect(cardTitles().filter((title) => INSTALL_CARD_TITLES.includes(title))).toEqual([])
    expect(settingsApi.getSettingsByCategory).not.toHaveBeenCalled()
  })

  it('name the install’s deployments once', async () => {
    await drawPage({ isOperator: true })
    expect(screen.getAllByText(INSTALL_DEPLOYMENTS)).toHaveLength(1)
  })
})
