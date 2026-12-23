/**
 * PRD-287 US-408 — a server key's allowed models after the key is made (Settings → API keys, PRD-293 US-409).
 *
 * Each key's row shows how many models a server key's requests may name ("None" when it names none), and
 * a person who may change keys gets "Edit allowed models": the several-at-once form changes the list and Save
 * sends it with `PATCH /api/api-keys/{id}` (orchestrator/api/api_keys.py), then reads the keys again. A refusal's
 * own sentence is shown in the dialog. A reader (the section drawn read-only) sees the count and no control.
 *
 * `apiClient` is a double; step-up is a pass-through (its flow is api-keys-step-up.test.tsx's), and
 * `themeErrorMessage` is the real one. The several-at-once form is a stand-in that adds one model (it has
 * its own tests in components/models).
 */
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn(), patch: vi.fn(), post: vi.fn() }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/lib/theme-host/api', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/theme-host/api')>()),
  useStepUp: (action: (...args: unknown[]) => unknown) => action,
}))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/api-keys',
}))
vi.mock('@/components/models/model-multi-picker', () => ({
  ModelMultiPicker: ({ value, onChange }: {
    value: { model_id: string; provider: string }[]
    onChange: (routes: { model_id: string; provider: string }[]) => void
  }) => (
    <button type="button" data-testid="multi-picker" onClick={() => onChange([...value, { model_id: 'gpt-x', provider: 'openrouter' }])}>
      pick
    </button>
  ),
}))

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { ApiKeysSection } from '../api-keys-section'
import { EDIT_KEY_MODELS, KEY_MODELS_SAVED } from '../key-models-copy'

function renderSection(readOnly = false) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <ApiKeysSection isOperator={false} readOnly={readOnly} />
    </QueryClientProvider>,
  )
}

const HAIKU = { provider: 'anthropic', model_id: 'claude-haiku-5-5' }
const SONNET = { provider: 'anthropic', model_id: 'claude-sonnet-5-5' }
const REFUSED = 'Only a server key has a model allow-list; this key is a public key.'

function key(id: string, name: string, changes: Record<string, unknown>) {
  return {
    id, name, key_prefix: 'ak_srv_ab...', key_type: 'server', permissions: ['agents:chat'], allowed_domains: null,
    rate_limit_requests: null, expires_at: null, created_at: '2026-12-01T10:00:00', last_used_at: null,
    is_active: true, model_allow_list: null, ...changes,
  }
}

const KEYS = [
  key('k1', 'Backend', { model_allow_list: [HAIKU, SONNET] }),
  key('k2', 'Game', {}),
  key('k3', 'Widget', { key_type: 'public', key_prefix: 'ak_pub_cd...' }),
]

function cells() {
  return screen.getAllByTestId('key-models').map((cell) => cell.textContent)
}

/** Opens the key's detail, where its models are (PRD-315 1.16). */
async function openDetail(name: string) {
  fireEvent.click(await screen.findByRole('button', { name }))
}

async function openEdit(name: string) {
  renderSection()
  await openDetail(name)
  fireEvent.click(screen.getByRole('button', { name: `${EDIT_KEY_MODELS}: ${name}` }))
  return screen.findByRole('dialog')
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
  vi.spyOn(console, 'error').mockImplementation(() => {})
  api.request.mockReset()
  api.request.mockResolvedValue(KEYS)
  api.patch.mockReset()
  api.patch.mockResolvedValue(KEYS[0])
  toast.success.mockReset()
  toast.error.mockReset()
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('a server key’s allowed models on its row', () => {
  it('each row shows how many models its requests may name', async () => {
    renderSection()
    await screen.findByText('Backend')
    expect(cells()).toEqual(['2 models', 'None', 'Not used'])
  })

  it('an owner changes the list: Save sends it with PATCH /api/api-keys/{id} and reloads the keys', async () => {
    const dialog = await openEdit('Backend')
    expect(within(dialog).getByTestId('allowed-models-list')).toHaveTextContent('claude-haiku-5-5')
    fireEvent.click(within(dialog).getByRole('button', { name: 'Choose models' }))
    fireEvent.click(await within(dialog).findByTestId('multi-picker'))
    fireEvent.click(within(dialog).getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(toast.success).toHaveBeenCalledWith(KEY_MODELS_SAVED))
    expect(api.patch).toHaveBeenCalledWith('/api/api-keys/k1', {
      model_allow_list: [HAIKU, SONNET, { model_id: 'gpt-x', provider: 'openrouter' }],
    })
    expect(api.request).toHaveBeenCalledTimes(2)
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  })

  it('a refusal shows the route’s own sentence and keeps the dialog open', async () => {
    api.patch.mockRejectedValue(Object.assign(new Error(REFUSED), { status: 422, body: { detail: REFUSED } }))
    const dialog = await openEdit('Game')
    fireEvent.click(within(dialog).getByRole('button', { name: 'Save' }))

    expect(await within(dialog).findByRole('alert')).toHaveTextContent(REFUSED)
    expect(api.patch).toHaveBeenCalledWith('/api/api-keys/k2', { model_allow_list: null })
    expect(toast.success).not.toHaveBeenCalled()
    expect(api.request).toHaveBeenCalledTimes(1)
  })

  it('a reader (the section drawn read-only) sees the count and no control', async () => {
    renderSection(true)
    await openDetail('Backend')
    expect(cells()).toEqual(['2 models', 'None', 'Not used'])
    expect(screen.queryByRole('button', { name: new RegExp(EDIT_KEY_MODELS) })).toBeNull()
  })

  it('a public key has no control, even for an owner', async () => {
    renderSection()
    await openDetail('Widget')
    await openDetail('Game')
    expect(screen.queryByRole('button', { name: `${EDIT_KEY_MODELS}: Widget` })).toBeNull()
    expect(screen.getByRole('button', { name: `${EDIT_KEY_MODELS}: Game` })).toBeInTheDocument()
  })
})
