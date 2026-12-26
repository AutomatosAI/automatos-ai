/**
 * PRD-285 §5.3 (US-106) and Wave 4 (§5.12, US-401) — the key form for "Your own model server". The registry
 * marks its key `key_optional`: the form labels the key optional, calls the address field "Address", shows the
 * provider's setup note, and saves with an empty key. Where the edition guards a workspace's endpoint (saas,
 * enterprise) the registry sends a public https:// example and a note, and the form shows both; the save is
 * the backend's guard, so the address is sent as typed. On a local install there is no such note.
 *
 * The registry comes from the mocked `apiClient.get` (one stable object per edition), so the hook's own
 * helpers run as they do in the app.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'

const postMock = vi.hoisted(() => vi.fn())
const toastError = vi.hoisted(() => vi.fn())
const NOTE = vi.hoisted(
  () => 'This install calls only a public https:// address: one inside a private network, or plain http://, is refused.',
)
const registries = vi.hoisted(() => {
  const base = {
    chat: true, embeddings: false, byok: true, platform_key: false, hosts_vendor_models: false, docs_url: null,
    terms_note: null, rate_limit_note: null,
  }
  const openai = { ...base, slug: 'openai', label: 'OpenAI', kind: 'direct', free: false, key_placeholder: 'sk-…', key_optional: false }
  const ownServer = {
    ...base, slug: 'own_server', label: 'Your own model server', kind: 'own', free: true,
    key_placeholder: 'Leave empty if your server takes no key', setup_note: 'Include /v1 in the address if your server needs it.',
    key_optional: true,
  }
  return {
    local: { edition: 'local', providers: [openai, { ...ownServer, endpoint_placeholder: 'http://model-server:8000/v1' }] },
    guarded: {
      edition: 'saas',
      providers: [openai, { ...ownServer, endpoint_placeholder: 'https://models.example.com/v1', endpoint_note: NOTE }],
    },
    current: null as unknown,
  }
})

vi.mock('@/lib/theme-host/api', async (actual) => ({ ...(await actual<object>()), useStepUp: <T,>(action: T): T => action }))
vi.mock('@/lib/api-client', () => ({
  apiClient: {
    get: (path: string) =>
      path === '/api/keys/providers' ? Promise.resolve(registries.current) : Promise.reject(new Error(`unexpected ${path}`)),
    post: (path: string, body: unknown) => postMock(path, body),
  },
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: toastError } }))

import { resetProviderRegistryCache } from '@/hooks/use-provider-registry'
import { ApiKeyForm } from '../api-key-form'

function renderForm(provider: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <ApiKeyForm fixedProvider={provider} onSaved={vi.fn()} onCancel={vi.fn()} />
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  resetProviderRegistryCache()
  registries.current = registries.local
  postMock.mockResolvedValue({
    id: 5, provider: 'own_server', display_name: null, masked_key: '', is_active: true, last_used_at: null,
    usage_count: 0, created_at: '2026-12-01T00:00:00Z',
    validation: { valid: true, message: 'Your model server answered.', tested_at: '2026-12-01T00:00:00Z' },
  })
})

afterEach(() => {
  cleanup()
  postMock.mockReset()
  toastError.mockReset()
})

describe('ApiKeyForm: your own model server (PRD-285)', () => {
  it('marks the key optional, asks for an Address, shows the setup note, and saves with no key', async () => {
    renderForm('own_server')

    expect(await screen.findByLabelText('API Key (optional)')).toHaveValue('')
    const address = screen.getByLabelText('Address')
    expect(address).toHaveAttribute('placeholder', 'http://model-server:8000/v1')
    expect(screen.queryByLabelText('Endpoint')).toBeNull()
    expect(screen.queryByTestId('endpoint-note')).toBeNull() // local: any address, no public-only note
    expect(screen.getByTestId('provider-notes')).toHaveTextContent('Include /v1 in the address if your server needs it.')

    fireEvent.change(address, { target: { value: ' http://10.0.0.5:8000/v1 ' } })
    fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))

    await waitFor(() => expect(postMock).toHaveBeenCalled())
    expect(toastError).not.toHaveBeenCalled()
    expect(postMock).toHaveBeenCalledWith('/api/keys', {
      provider: 'own_server', api_key: '', display_name: '', base_url: 'http://10.0.0.5:8000/v1',
    })
  })
})

describe('ApiKeyForm: your own model server on a shared install (PRD-285 Wave 4)', () => {
  beforeEach(() => {
    registries.current = registries.guarded
  })

  it('asks for a public https:// address and says why under the field', async () => {
    renderForm('own_server')
    const address = await screen.findByLabelText('Address')
    expect(address).toHaveAttribute('placeholder', 'https://models.example.com/v1')
    expect(screen.getByTestId('endpoint-note')).toHaveTextContent(NOTE)
  })

  it('sends the address as typed: the backend guards it', async () => {
    renderForm('own_server')
    fireEvent.change(await screen.findByLabelText('Address'), { target: { value: 'https://models.example.com/v1' } })
    fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))

    await waitFor(() => expect(postMock).toHaveBeenCalled())
    expect(postMock).toHaveBeenCalledWith('/api/keys', {
      provider: 'own_server', api_key: '', display_name: '', base_url: 'https://models.example.com/v1',
    })
  })

  it('shows no address and no address note for a provider whose key takes no address', async () => {
    renderForm('openai')
    await waitFor(() => expect(screen.getByLabelText('API Key')).toHaveAttribute('placeholder', 'sk-…'))
    expect(screen.queryByLabelText('Address')).toBeNull()
    expect(screen.queryByTestId('endpoint-note')).toBeNull()
  })
})
