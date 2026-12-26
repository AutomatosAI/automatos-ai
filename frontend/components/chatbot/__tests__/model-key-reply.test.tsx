/**
 * PRD-287 §4.8 (D12, US-502) — Auto's reply draws the shared key card for each provider it asked a key for: its live
 * `modelKeys` (the `turn_parts` frame) or, reloaded, its saved `model_key@1` parts. MessageWithReceipts hands them to
 * ThreadCards, which draws the key card (rendered for real here, over a stubbed apiClient that answers the provider
 * registry, the catalogue's providers block and the key save in their wire shapes).
 *
 * An owner gets the form; an editor reads who can add a key; where the install keeps keys to itself (D14) the card says
 * the administrator sets them. A save goes through `POST /api/keys` once; afterwards the key is nowhere: not on the
 * page, not in a message, not in a cache or a store, not in any other request.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ChatMessage } from '@/types'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))
const ws = vi.hoisted(() => ({ role: 'owner' }))
const chatMocks = vi.hoisted(() => ({ setMessages: vi.fn(), regenerate: vi.fn() }))

vi.mock('@/lib/theme-host/api', async (actual) => ({ ...(await actual<object>()), useStepUp: <T,>(action: T): T => action }))
vi.mock('../message', () => ({
  Message: ({ message }: { message: ChatMessage }) => <div data-testid="the-message">{message.content}</div>,
}))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', role: ws.role }, isLoading: false }),
  useWorkspaceOptional: () => null,
}))

import { CHECKING_WHO_ADDS_KEYS, askForKeyFor, installSetsKeys, keyWorks } from '@/components/models/key-card/key-card-copy'
import { autoNowRunsOn } from '@/components/settings/models/agents/agent-move-copy'
import { SUMMARY_PATH } from '@/components/settings/models/use-models-summary'
import { ADD_KEY_PATH } from '@/components/settings/use-add-api-key'
import {
  PROVIDER_REGISTRY_PATH, STATIC_PROVIDER_FALLBACK, resetProviderRegistryCache,
} from '@/hooks/use-provider-registry'
import { MessageWithReceipts } from '../message-with-receipts'

/** A made-up key: short, and no real credential's shape. */
const KEY = 'sk-fake9x'
const SILENT = { log: () => undefined, warn: () => undefined, error: () => undefined }
const TEXT = { type: 'text', text: 'Writer needs an OpenAI key to run on gpt-x. Add one here.' }
const OPENAI_PART = { type: 'model_key@1', provider: 'openai', label: 'OpenAI', needs_address: false, reason: 'So Writer can run on gpt-x.' }
const AZURE_PART = { type: 'model_key@1', provider: 'azure', label: 'Azure OpenAI', needs_address: true, reason: null }

const world = vi.hoisted(() => ({ workspaceKeys: true, keyState: '', summary: 'answers' }))
let client: QueryClient

function group(provider: string, label: string, keyState: string) {
  return { provider, label, callable: keyState === 'works', key_state: keyState, model_count: 3, models_a_key_would_add: 3 }
}

function answerGet(path: string) {
  if (path === PROVIDER_REGISTRY_PATH) return Promise.resolve({ ...STATIC_PROVIDER_FALLBACK, workspace_keys: world.workspaceKeys })
  if (path === SUMMARY_PATH && world.summary === 'pending') return new Promise(() => undefined)
  if (path === SUMMARY_PATH && world.summary === 'fails') return Promise.reject(new Error('the read failed'))
  if (path === SUMMARY_PATH) {
    return Promise.resolve({ models: [], total: 0, provider_groups: [group('openai', 'OpenAI', world.keyState), group('azure', 'Azure OpenAI', '')] })
  }
  return Promise.reject(new Error(`unexpected read ${path}`))
}

function savedKey(provider: string, valid: boolean, message: string) {
  return {
    id: 5, provider, display_name: null, masked_key: 'sk-...9x', is_active: valid, last_used_at: null, usage_count: 0,
    created_at: '2026-12-03T00:00:00Z', validation: { valid, message, tested_at: null },
    auto_move: valid ? { moved: true, code: 'moved', provider, model_id: 'gpt-x', reason: null } : null,
  }
}

function reply(parts: readonly unknown[] = [TEXT], extra: Record<string, unknown> = {}): ChatMessage {
  return { id: 'a1', role: 'assistant', content: TEXT.text, parts, ...extra } as unknown as ChatMessage
}

function wrapper({ children }: { children: ReactNode }) {
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>
}

function renderReply(message: ChatMessage) {
  return render(
    <MessageWithReceipts chatId="c1" message={message}
      setMessages={chatMocks.setMessages as never} regenerate={chatMocks.regenerate} />,
    { wrapper },
  )
}

async function saveKey(extra: () => void = () => undefined) {
  fireEvent.change(await screen.findByTestId('model-key-key-input'), { target: { value: KEY } })
  extra()
  fireEvent.click(screen.getByTestId('model-key-connect'))
}

beforeEach(() => {
  api.get.mockReset()
  api.post.mockReset()
  api.get.mockImplementation(answerGet)
  chatMocks.setMessages.mockReset()
  chatMocks.regenerate.mockReset()
  resetProviderRegistryCache()
  Object.assign(world, { workspaceKeys: true, keyState: '', summary: 'answers' })
  ws.role = 'owner'
  client = new QueryClient({ logger: SILENT, defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  window.localStorage.clear()
  window.sessionStorage.clear()
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('a reply that asked for a key', () => {
  it("draws the key card for an owner, fixed to the part's provider, with its reason, under the reply", async () => {
    renderReply(reply([TEXT, OPENAI_PART]))

    const input = await screen.findByTestId('model-key-key-input')
    expect(input).toHaveAttribute('type', 'password')
    const card = screen.getByTestId('model-key-card')
    expect(card).toHaveAttribute('data-provider', 'openai')
    expect(card).toHaveTextContent('Add a key for OpenAI')
    expect(within(card).getByTestId('model-key-reason')).toHaveTextContent('So Writer can run on gpt-x.')
    expect(screen.getByTestId('the-message').compareDocumentPosition(card) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('draws it from the live frame too, before anything is saved', async () => {
    renderReply(reply([TEXT], { modelKeys: [{ provider: 'openai', label: 'OpenAI', needsAddress: false, reason: null }] }))
    expect(await screen.findByTestId('model-key-key-input')).toBeInTheDocument()
  })

  it('an editor reads who can add a key, and gets no form', async () => {
    ws.role = 'editor'
    renderReply(reply([TEXT, OPENAI_PART]))

    expect(await screen.findByText(askForKeyFor('OpenAI'))).toBeInTheDocument()
    expect(screen.getByTestId('model-key-card')).toHaveAttribute('data-state', 'ask')
    expect(screen.queryByTestId('model-key-key-input')).toBeNull()
  })

  it('where the install keeps keys to itself (D14), the card says its administrator sets them, with no form', async () => {
    world.workspaceKeys = false
    renderReply(reply([TEXT, OPENAI_PART]))

    expect(await screen.findByText(installSetsKeys('OpenAI'))).toBeInTheDocument()
    expect(screen.queryByTestId('model-key-key-input')).toBeNull()
  })

  it('a reply reloaded after a key for its provider works says so, with no form', async () => {
    world.keyState = 'works'
    renderReply(reply([TEXT, OPENAI_PART]))

    expect(await screen.findByText(keyWorks('OpenAI'))).toBeInTheDocument()
    expect(screen.queryByTestId('model-key-key-input')).toBeNull()
  })

  it('while it is not known whether the provider has a working key, says it is checking and draws no form', async () => {
    world.summary = 'pending'
    renderReply(reply([TEXT, OPENAI_PART]))

    expect(await screen.findByText(CHECKING_WHO_ADDS_KEYS)).toBeInTheDocument()
    expect(screen.getByTestId('model-key-card')).toHaveAttribute('data-state', 'checking')
    expect(screen.queryByTestId('model-key-key-input')).toBeNull()
  })

  it('draws the form when the read of working keys failed: a failed read must not stop a person adding a key', async () => {
    world.summary = 'fails'
    renderReply(reply([TEXT, OPENAI_PART]))

    expect(await screen.findByTestId('model-key-key-input')).toBeInTheDocument()
    expect(screen.queryByText(CHECKING_WHO_ADDS_KEYS)).toBeNull()
  })

  it('draws one card per provider, in order, each once', async () => {
    renderReply(reply([TEXT, AZURE_PART, OPENAI_PART, AZURE_PART]))

    await waitFor(() => expect(screen.getAllByTestId('model-key-key-input')).toHaveLength(2))
    expect(screen.getAllByTestId('model-key-card').map((card) => card.getAttribute('data-provider'))).toEqual(['azure', 'openai'])
  })
})

describe('saving from the card in chat', () => {
  it("saves through POST /api/keys once, with the address when the provider's key needs one", async () => {
    api.post.mockResolvedValue(savedKey('azure', true, 'API key is valid'))
    renderReply(reply([TEXT, AZURE_PART]))

    await saveKey(() => {
      fireEvent.change(screen.getByLabelText('Endpoint'), { target: { value: 'https://acme.openai.azure.com' } })
    })

    await waitFor(() => expect(api.post).toHaveBeenCalledTimes(1))
    expect(api.post).toHaveBeenCalledWith(ADD_KEY_PATH, { provider: 'azure', api_key: KEY, base_url: 'https://acme.openai.azure.com' })
  })

  it('shows the follow-up after a key that passed, and nothing of the key is left anywhere', async () => {
    api.post.mockResolvedValue(savedKey('openai', true, 'API key is valid'))
    renderReply(reply([TEXT, OPENAI_PART]))

    await saveKey()

    expect(await screen.findByText(autoNowRunsOn('gpt-x', 'OpenAI'))).toBeInTheDocument()
    expect(screen.queryByTestId('model-key-form')).toBeNull()
    await waitFor(() => expect(client.getMutationCache().getAll()).toHaveLength(0))
    const kept = JSON.stringify([
      document.body.innerHTML,
      Array.from(document.querySelectorAll('input')).map((input) => input.value),
      client.getQueryCache().getAll().map((query) => query.state),
      { ...window.localStorage }, { ...window.sessionStorage }, window.location.href,
    ])
    expect(kept).not.toContain(KEY)
    expect(chatMocks.setMessages).not.toHaveBeenCalled()
    expect(chatMocks.regenerate).not.toHaveBeenCalled()
    expect(JSON.stringify(api.get.mock.calls)).not.toContain(KEY)
    expect(api.post).toHaveBeenCalledTimes(1)
    expect(api.post.mock.calls[0]).toEqual([ADD_KEY_PATH, { provider: 'openai', api_key: KEY }])
  })

  it("keeps the form after a refused key, with the provider's own words, and the key in the field", async () => {
    api.post.mockResolvedValue(savedKey('openai', false, 'Incorrect API key provided (401).'))
    renderReply(reply([TEXT, OPENAI_PART]))

    await saveKey()

    expect(await screen.findByText('Incorrect API key provided (401).')).toBeInTheDocument()
    expect(screen.getByTestId('model-key-key-input')).toHaveValue(KEY)
    expect(screen.queryByTestId('key-follow-up')).toBeNull()
  })
})

describe('no card', () => {
  it('for a part with no provider', () => {
    renderReply(reply([TEXT, { type: 'model_key@1', label: 'OpenAI', reason: 'No provider.' }]))
    expect(screen.queryByTestId('thread-model-keys')).toBeNull()
    expect(screen.queryByTestId('model-key-card')).toBeNull()
  })

  it('on a user message', () => {
    renderReply({ id: 'u1', role: 'user', content: 'hi', parts: [OPENAI_PART] } as unknown as ChatMessage)
    expect(screen.queryByTestId('model-key-card')).toBeNull()
  })
})
