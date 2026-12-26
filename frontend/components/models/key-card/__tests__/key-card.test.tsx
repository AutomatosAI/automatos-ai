/**
 * PRD-287 §4.8 (D12, US-502) — the one key card, told a provider (as Auto's chat part tells it).
 *
 * It draws the masked entry for that provider with its reason, saves through the shared `useAddApiKey`
 * (`POST /api/keys` once, the address included where the provider's key needs one), shows the save's follow-up in
 * place of the form after a pass, keeps the form and the typed key with the provider's words on a refused key or
 * a failed request, takes an answer with no check as not passed, says its result once (no toast), and keeps the
 * key nowhere once a save passed. The apiClient double answers the key route in its wire shape (`ApiKeyOut`).
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))

vi.mock('@/lib/theme-host/api', async (actual) => ({ ...(await actual<object>()), useStepUp: <T,>(action: T): T => action }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('sonner', () => ({ toast }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', role: 'owner' }, isLoading: false }),
  useWorkspaceOptional: () => null,
}))

import { autoNowRunsOn } from '@/components/settings/models/agents/agent-move-copy'
import type { KeyFollowUpFields } from '@/components/settings/models/agents/agent-move-types'
import { resetProviderRegistryCache } from '@/hooks/use-provider-registry'
import { KeyCard, type KeyCardProps } from '../key-card'
import { KEY_DID_NOT_VALIDATE, keyWorks } from '../key-card-copy'

/** A made-up key: short, and no real credential's shape. */
const KEY = 'sk-fake9x'
const REASON = 'So Writer can run on gpt-x.'
const REFUSAL = 'Incorrect API key provided (401).'
const SILENT = { log: () => undefined, warn: () => undefined, error: () => undefined }

let client: QueryClient

function wrapper({ children }: { children: ReactNode }) {
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>
}

function savedKey(valid: boolean, message: string, followUp: KeyFollowUpFields = {}) {
  return {
    id: 4, provider: 'openai', display_name: null, masked_key: 'sk-...9x', is_active: valid, last_used_at: null,
    usage_count: 0, created_at: '2026-12-03T00:00:00Z', validation: { valid, message, tested_at: null }, ...followUp,
  }
}

function renderCard(props: Partial<KeyCardProps> = {}) {
  return render(<KeyCard provider="openai" label="OpenAI" reason={REASON} {...props} />, { wrapper })
}

function enterKey(value = KEY) {
  fireEvent.change(screen.getByTestId('model-key-key-input'), { target: { value } })
}

function connect() {
  fireEvent.click(screen.getByTestId('model-key-connect'))
}

/**
 * Everything the page and the client still hold, as text; `fields` includes what the inputs hold. Without it
 * the inputs' own values are left out of the page too (React mirrors a field's value into its attribute).
 */
function everythingKept(fields = true): string {
  const page = document.body.cloneNode(true) as HTMLElement
  if (!fields) page.querySelectorAll('input').forEach((input) => input.removeAttribute('value'))
  const inputs = fields ? Array.from(document.querySelectorAll('input')).map((input) => input.value) : []
  const queries = client.getQueryCache().getAll().map((query) => query.state)
  const mutations = client.getMutationCache().getAll().map((mutation) => mutation.state)
  const stores = [window.localStorage, window.sessionStorage].map((store) => JSON.stringify({ ...store }))
  return JSON.stringify([page.innerHTML, inputs, queries, mutations, stores, window.location.href])
}

beforeEach(() => {
  api.get.mockReset()
  api.post.mockReset()
  toast.success.mockReset()
  toast.error.mockReset()
  resetProviderRegistryCache()
  client = new QueryClient({ logger: SILENT, defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  window.localStorage.clear()
  window.sessionStorage.clear()
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the key card for one provider', () => {
  it("draws the provider's masked entry, with the part's reason as its one line", () => {
    renderCard()

    expect(screen.getByTestId('model-key-card')).toHaveAttribute('data-provider', 'openai')
    expect(screen.getByText('Add a key for OpenAI')).toBeInTheDocument()
    expect(screen.getByTestId('model-key-reason')).toHaveTextContent(REASON)
    const input = screen.getByLabelText('API Key')
    expect(input).toHaveAttribute('type', 'password')
    expect(input).toHaveAttribute('autocomplete', 'off')
    expect(screen.getByRole('button', { name: 'Connect OpenAI' })).toBeDisabled()
    // A card for one provider offers no other provider and no onboarding framing.
    expect(screen.queryByTestId('model-key-others-toggle')).toBeNull()
    expect(screen.queryByText(/keep auto running/i)).toBeNull()
  })

  it('saves through POST /api/keys once, with the provider and the key', async () => {
    api.post.mockResolvedValue(savedKey(true, 'API key is valid'))
    renderCard()

    enterKey()
    connect()

    await waitFor(() => expect(screen.getByTestId('model-key-result')).toHaveTextContent('API key is valid'))
    expect(api.post).toHaveBeenCalledTimes(1)
    expect(api.post).toHaveBeenCalledWith('/api/keys', { provider: 'openai', api_key: KEY })
  })

  it("sends the address as base_url when the provider's key is saved with one", async () => {
    api.post.mockResolvedValue(savedKey(true, 'Reached your server'))
    renderCard({ provider: 'own_server', label: 'Your model server', needsAddress: true, reason: null })

    enterKey()
    fireEvent.change(screen.getByLabelText('Endpoint'), { target: { value: 'https://models.example.com/v1' } })
    connect()

    await waitFor(() => expect(api.post).toHaveBeenCalledTimes(1))
    expect(api.post).toHaveBeenCalledWith('/api/keys', {
      provider: 'own_server', api_key: KEY, base_url: 'https://models.example.com/v1',
    })
    expect(screen.queryByTestId('model-key-reason')).toBeNull()
  })

  it("shows the save's follow-up in place of the form after a key that passed", async () => {
    api.post.mockResolvedValue(savedKey(true, 'API key is valid', {
      auto_move: { moved: true, code: 'moved', provider: 'openai', model_id: 'gpt-x', reason: null },
    }))
    const onSaved = vi.fn()
    renderCard({ onSaved })

    enterKey()
    connect()

    await waitFor(() => expect(screen.getByTestId('key-follow-up')).toBeInTheDocument())
    expect(screen.getByTestId('auto-move-line')).toHaveTextContent(autoNowRunsOn('gpt-x', 'OpenAI'))
    expect(screen.getByTestId('model-key-result')).toHaveAttribute('data-outcome', 'passed')
    expect(screen.queryByTestId('model-key-form')).toBeNull()
    expect(onSaved).toHaveBeenCalledTimes(1)
  })

  it("keeps the form after a refused key, with the provider's own words", async () => {
    api.post.mockResolvedValue(savedKey(false, REFUSAL))
    const onSaved = vi.fn()
    renderCard({ onSaved })

    enterKey()
    connect()

    await waitFor(() => expect(screen.getByTestId('model-key-result')).toHaveTextContent(REFUSAL))
    expect(screen.getByTestId('model-key-result')).toHaveAttribute('data-outcome', 'refused')
    expect(screen.getByTestId('model-key-form')).toBeInTheDocument()
    expect(screen.queryByTestId('key-follow-up')).toBeNull()
    expect(onSaved).not.toHaveBeenCalled()
    expect(screen.getByTestId('model-key-key-input')).toHaveValue(KEY)
  })

  it('keeps the typed key in the field when the save fails, so the person can correct it', async () => {
    api.post.mockRejectedValue(new Error('Could not reach the provider.'))
    renderCard()

    enterKey()
    connect()

    await waitFor(() => expect(screen.getByTestId('model-key-result')).toHaveTextContent('Could not reach the provider.'))
    expect(screen.getByTestId('model-key-key-input')).toHaveValue(KEY)
  })

  it('takes an answer with no check as not validated, and keeps the form and the key', async () => {
    api.post.mockResolvedValue({ ...savedKey(true, ''), validation: null })
    const onSaved = vi.fn()
    renderCard({ onSaved })

    enterKey()
    connect()

    await waitFor(() => expect(screen.getByTestId('model-key-result')).toHaveAttribute('data-outcome', 'refused'))
    expect(screen.getByTestId('model-key-result')).toHaveTextContent(KEY_DID_NOT_VALIDATE)
    expect(screen.getByTestId('model-key-key-input')).toHaveValue(KEY)
    expect(onSaved).not.toHaveBeenCalled()
  })

  it.each([
    { what: 'a pass', answer: savedKey(true, 'API key is valid') },
    { what: 'a refused key', answer: savedKey(false, REFUSAL) },
    { what: 'an answer with no check', answer: { ...savedKey(true, ''), validation: null } },
  ])('says its result once: no toast after $what', async ({ answer }) => {
    api.post.mockResolvedValue(answer)
    renderCard()

    enterKey()
    connect()

    await waitFor(() => expect(screen.getByTestId('model-key-result')).toBeInTheDocument())
    expect(toast.success).not.toHaveBeenCalled()
    expect(toast.error).not.toHaveBeenCalled()
  })

  it('shows no toast for a failed request either', async () => {
    api.post.mockRejectedValue(new Error('Could not reach the provider.'))
    renderCard()

    enterKey()
    connect()

    await waitFor(() => expect(screen.getByTestId('model-key-result')).toBeInTheDocument())
    expect(toast.error).not.toHaveBeenCalled()
  })

  it("keeps the form with the server's words when the save fails", async () => {
    api.post.mockRejectedValue(new Error('Only an owner or admin can add a key.'))
    renderCard()

    enterKey()
    connect()

    await waitFor(() => expect(screen.getByTestId('model-key-result')).toHaveTextContent('Only an owner or admin can add a key.'))
    expect(screen.getByTestId('model-key-form')).toBeInTheDocument()
  })

  it.each([
    { outcome: 'passed', answer: savedKey(true, 'API key is valid') },
    { outcome: 'refused', answer: savedKey(false, REFUSAL) },
  ])('keeps the key nowhere once a $outcome save answered: only the one request body held it', async ({ outcome, answer }) => {
    api.post.mockResolvedValue(answer)
    const logged = (['log', 'info', 'warn', 'error', 'debug'] as const).map((level) =>
      vi.spyOn(console, level).mockImplementation(() => undefined),
    )
    renderCard()

    enterKey()
    connect()

    await waitFor(() => expect(screen.getByTestId('model-key-result')).toBeInTheDocument())
    await waitFor(() => expect(client.getMutationCache().getAll()).toHaveLength(0))
    // A refused key stays in the field for the person to correct; nothing else holds it.
    expect(everythingKept(outcome === 'passed')).not.toContain(KEY)
    for (const spy of logged) expect(JSON.stringify(spy.mock.calls)).not.toContain(KEY)
    expect(api.get.mock.calls.flat().join(' ')).not.toContain(KEY)
    expect(api.post).toHaveBeenCalledTimes(1)
    expect(api.post.mock.calls[0][1]).toEqual({ provider: 'openai', api_key: KEY })
  })

  it('says the provider has a key that works, with no form, when told so', () => {
    renderCard({ hasWorkingKey: true })

    expect(screen.getByTestId('model-key-card')).toHaveAttribute('data-state', 'works')
    expect(screen.getByTestId('model-key-notice')).toHaveTextContent(keyWorks('OpenAI'))
    expect(screen.queryByTestId('model-key-key-input')).toBeNull()
  })
})
