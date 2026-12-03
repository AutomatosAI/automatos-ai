/**
 * PRD-287 US-302 — the closed field: each state drawn from the page's props and the catalogue's
 * answer for the stored model, and the popup it opens. The apiClient double answers the field's
 * own lookup (`limit=200`) with `setWorld({ lookup })`, and the popup's list from catalog-world.ts.
 */
import { useState } from 'react'
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', role: 'owner' }, isLoading: false }),
}))

import { resetProviderRegistryCache } from '@/hooks/use-provider-registry'
import {
  CHECKING_MODEL, CHOOSE_A_MODEL, FOLLOWS_INSTALL_DEFAULT, KEY_REFUSED_STATE, OUTSIDE_LIMIT, OUTSIDE_LOCK, POPUP_TITLE, RETIRED,
  RETIRED_STATE, SET_BY_INSTALL, runningThrough,
} from '../model-copy'
import { ModelField } from '../model-field'
import type { ModelFieldProps } from '../model-field'
import type { CatalogAnswer } from '../model-types'
import { SONNET, catalogRequests, routeAnswer, setWorld } from './catalog-world'
import { ANTHROPIC, NO_KEY, answer, group, model } from './model-fixtures'

const WAIT = { timeout: 3000 }

type FieldOptions = Partial<Omit<ModelFieldProps, 'value' | 'onChange'>>

/** A page holding the pair, as the agent screens do, with the field in place of a dropdown. */
function Page({ initial, onChange, options }: { initial: { model_id: string; provider: string }; onChange: ModelFieldProps['onChange']; options: FieldOptions }) {
  const [value, setValue] = useState(initial)
  const change = (modelId: string, provider: string) => {
    setValue({ model_id: modelId, provider })
    onChange(modelId, provider)
  }
  return <ModelField label="Model" purpose="agent" {...options} value={value} onChange={change} />
}

function renderField(lookup: CatalogAnswer | null, options: FieldOptions = {}, initial = { model_id: 'claude-sonnet', provider: 'anthropic' }) {
  setWorld({ lookup })
  const onChange = vi.fn()
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  render(<Page initial={initial} onChange={onChange} options={options} />, { wrapper })
  return onChange
}

function fieldButton(): HTMLElement {
  return within(screen.getByTestId('model-field')).getAllByRole('button')[0]
}

/** The state line once the lookup has answered (not "Checking this model…"). */
async function status(): Promise<HTMLElement> {
  return waitFor(() => {
    const line = screen.getByTestId('model-field-status')
    if (line.textContent === CHECKING_MODEL) throw new Error('still checking')
    return line
  }, WAIT)
}

beforeEach(() => {
  resetProviderRegistryCache()
  api.get.mockReset()
  api.get.mockImplementation(routeAnswer)
})

afterEach(cleanup)

describe('what the field shows', () => {
  it('names the model and who pays, and no serving provider when it is the maker', async () => {
    renderField(answer([SONNET], [ANTHROPIC]))
    await waitFor(() => expect(screen.getByTestId('model-field-who-pays')).toHaveTextContent('Your key'), WAIT)
    expect(fieldButton()).toHaveTextContent('Claude Sonnet')
    expect(fieldButton()).toHaveAccessibleName('Model: Claude Sonnet, Your key')
    expect(screen.queryByTestId('model-field-served-by')).toBeNull()
    const lookup = catalogRequests(api.get.mock.calls)[0]
    expect(lookup.get('search')).toBe('claude-sonnet')
    expect(lookup.get('provider')).toBe('anthropic')
    expect(lookup.get('include_no_tools')).toBe('true')
  })

  it('names the provider serving it when that is not its maker', async () => {
    const routed = model({
      model_id: 'anthropic/claude-sonnet', display_name: 'Claude Sonnet', provider: 'anthropic',
      serving_provider: 'openrouter', serving_provider_label: 'OpenRouter', who_pays: 'credits',
    })
    renderField(answer([routed], [group({ provider: 'openrouter', label: 'OpenRouter', who_pays: 'credits' })]), {},
      { model_id: 'anthropic/claude-sonnet', provider: 'openrouter' })
    expect(await screen.findByTestId('model-field-served-by', {}, WAIT)).toHaveTextContent('through OpenRouter')
    expect(screen.getByTestId('model-field-who-pays')).toHaveTextContent('Paid with credits')
  })

  it('says why the model cannot run, in the server’s sentence', async () => {
    const closed = model({ model_id: 'claude-sonnet', display_name: 'Claude Sonnet', callable: false, who_pays: null, choosable: false, not_choosable_reason: NO_KEY })
    renderField(answer([closed], [ANTHROPIC]))
    const line = await status()
    expect(line).toHaveTextContent(NO_KEY.message)
    expect(line).toHaveAttribute('data-tone', 'problem')
  })

  it('says when the provider refused the key the model runs on', async () => {
    renderField(answer([SONNET], [{ ...ANTHROPIC, key_state: 'refused' }]))
    const line = await status()
    expect(line).toHaveTextContent(`${KEY_REFUSED_STATE}. The key saved for Anthropic was refused by the provider`)
    expect(line).toHaveAttribute('data-tone', 'problem')
  })

  it('says a model the catalogue no longer lists is retired, or outside the install lock', async () => {
    renderField(answer([], [ANTHROPIC]))
    expect(await status()).toHaveTextContent(`${RETIRED_STATE}. ${RETIRED}`)
    cleanup()
    renderField(answer([], null))
    expect(await status()).toHaveTextContent(OUTSIDE_LOCK)
  })

  it('says a model off the owner list is outside the limit, in the server sentence, never retired', async () => {
    const sentence = 'This workspace is limited to chosen models, and claude-sonnet on Anthropic is not on its list. An owner or admin can add it in Settings → Models.'
    const outside = model({
      model_id: 'claude-sonnet', display_name: 'Claude Sonnet', choosable: false,
      not_choosable_reason: { code: 'outside_limit', message: sentence },
    })
    api.get.mockImplementation((path: string) => {
      const url = new URL(path, 'http://core.test')
      if (url.pathname !== '/api/marketplace/llm/catalog' || url.searchParams.get('limit') !== '200') return routeAnswer(path)
      const listed = url.searchParams.get('purpose') === 'list'
      return Promise.resolve({ ...answer(listed ? [outside] : [], [ANTHROPIC]), limited: true })
    })
    renderField(null)
    const line = await status()
    expect(line).toHaveTextContent(`${OUTSIDE_LIMIT}. ${sentence}`)
    expect(line).not.toHaveTextContent(RETIRED)
    expect(line).toHaveAttribute('data-tone', 'problem')
    expect(fieldButton()).toHaveTextContent('Claude Sonnet')
    const purposes = catalogRequests(api.get.mock.calls).map((params) => params.get('purpose'))
    expect(purposes).toContain('agent')
    expect(purposes).toContain('list')
  })

  it('says it is running through the fallback, from the catalogue’s served_by, and shows no problem', async () => {
    const OPENAI_NO_KEY = group({ provider: 'openai', label: 'OpenAI', callable: false, who_pays: null, reason: NO_KEY, key_state: null })
    const OPENROUTER = group({ provider: 'openrouter', label: 'OpenRouter', who_pays: 'credits' })
    const served = model({
      model_id: 'gpt-x', display_name: 'GPT X', serving_provider: 'openai', serving_provider_label: 'OpenAI',
      callable: false, who_pays: null, choosable: false, not_choosable_reason: NO_KEY, served_by: 'openrouter',
    })
    renderField(answer([served], [OPENROUTER, OPENAI_NO_KEY]), {}, { model_id: 'gpt-x', provider: 'openai' })
    const line = await status()
    expect(line).toHaveTextContent(runningThrough('OpenRouter', 'OpenAI'))
    expect(line).toHaveTextContent('Running through OpenRouter (no OpenAI key).')
    expect(line).not.toHaveTextContent(NO_KEY.message)
    expect(line).toHaveAttribute('data-tone', 'muted')
    fireEvent.click(fieldButton())
    const dialog = await screen.findByRole('dialog', {}, WAIT)
    expect(within(dialog).queryByTestId('model-popup-band')).toBeNull()
  })

  it('a model the fallback would serve but the limit bars still cannot run', async () => {
    const OPENAI_NO_KEY = group({ provider: 'openai', label: 'OpenAI', callable: false, who_pays: null, reason: NO_KEY, key_state: null })
    const outside = model({
      model_id: 'gpt-x', display_name: 'GPT X', serving_provider: 'openai', serving_provider_label: 'OpenAI', callable: false,
      who_pays: null, choosable: false, served_by: 'openrouter',
      not_choosable_reason: { code: 'outside_limit', message: 'This workspace is limited to chosen models.' },
    })
    renderField(answer([outside], [OPENAI_NO_KEY]), {}, { model_id: 'gpt-x', provider: 'openai' })
    const line = await status()
    expect(line).toHaveTextContent(`${OUTSIDE_LIMIT}. This workspace is limited to chosen models.`)
    expect(line).toHaveAttribute('data-tone', 'problem')
  })

  it('names a key the provider refused, in the server’s sentence', async () => {
    const sentence = 'Anthropic refused your key "Team key". Replace it in Settings, or switch off \'use my key\' for Anthropic to run on credits.'
    const refused = model({
      model_id: 'claude-sonnet', display_name: 'Claude Sonnet', callable: false, who_pays: null, choosable: false,
      not_choosable_reason: { code: 'key_refused', message: sentence },
    })
    renderField(answer([refused], [{ ...ANTHROPIC, callable: false, key_state: 'refused' }]))
    const line = await status()
    expect(line).toHaveTextContent(`${KEY_REFUSED_STATE}. ${sentence}`)
    expect(line).toHaveAttribute('data-tone', 'problem')
  })

  it('says Auto follows the install’s default', async () => {
    renderField(answer([SONNET], [ANTHROPIC]), { purpose: 'auto', followsInstallDefault: true })
    expect(screen.getByTestId('model-field-default')).toHaveTextContent(FOLLOWS_INSTALL_DEFAULT)
  })

  it('asks for a model when none is held, and reads nothing', () => {
    renderField(null, {}, { model_id: '', provider: '' })
    expect(fieldButton()).toHaveTextContent(CHOOSE_A_MODEL)
    expect(catalogRequests(api.get.mock.calls)).toHaveLength(0)
  })
})

describe('the popup it opens', () => {
  it('opens the popup from the button, with the band when the model cannot run', async () => {
    const closed = model({ model_id: 'claude-sonnet', display_name: 'Claude Sonnet', callable: false, who_pays: null, choosable: false, not_choosable_reason: NO_KEY })
    renderField(answer([closed], [ANTHROPIC]))
    await status()
    fireEvent.click(fieldButton())
    const dialog = await screen.findByRole('dialog', {}, WAIT)
    expect(within(dialog).getByText(POPUP_TITLE)).toBeInTheDocument()
    expect(within(dialog).getByTestId('model-popup-band')).toHaveTextContent(NO_KEY.message)
  })

  it('hands the page the model id and its serving provider, and closes', async () => {
    const onChange = renderField(answer([SONNET], [ANTHROPIC]))
    fireEvent.click(fieldButton())
    const dialog = await screen.findByRole('dialog', {}, WAIT)
    const haiku = await within(dialog).findByRole('button', { name: 'Claude Haiku' }, WAIT)
    fireEvent.click(haiku)
    expect(onChange).toHaveBeenCalledWith('claude-haiku', 'anthropic')
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull(), WAIT)
  })

  it('is not changeable when the install set the model, and says so', async () => {
    renderField(answer([SONNET], [ANTHROPIC]), { setByInstall: true })
    expect(screen.getByTestId('model-field-install')).toHaveTextContent(SET_BY_INSTALL)
    expect(fieldButton()).toBeDisabled()
    fireEvent.click(fieldButton())
    expect(screen.queryByRole('dialog')).toBeNull()
  })
})
