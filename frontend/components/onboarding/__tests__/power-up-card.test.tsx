/**
 * PRD-222 US-013 — the power-up card.
 *
 * Renders at the powerup stage (and embedded for US-014's exhausted banner),
 * takes a masked key, posts it to the existing BYOK endpoint, and renders the
 * live validation result in-flow — success (full catalog unlocked) or the
 * provider's own error. Dismiss leaves chat usable. The raw key is masked, never
 * logged, and never written to a client-side store.
 *
 * Pure/mocked — apiClient, the workspace provider, and next/link are stubbed.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { cleanup, render, screen, fireEvent, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

// Obviously-fake key (gitleaks-safe) — never a real credential format.
const FAKE_KEY = 'sk-or-FAKEKEY-not-a-real-key-000000'

const { postMock, refreshMock, useWorkspaceMock } = vi.hoisted(() => ({
  postMock: vi.fn(),
  refreshMock: vi.fn(async () => {}),
  useWorkspaceMock: vi.fn(),
}))

vi.mock('@/lib/api-client', () => ({ apiClient: { post: postMock } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => useWorkspaceMock(),
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: Record<string, unknown>) => (
    <a href={href as string} {...(rest as Record<string, string>)}>
      {children as React.ReactNode}
    </a>
  ),
}))

import { CANNOT_RUN_KEY } from '@/components/settings/models/agents/agent-move-types'
import { PowerUpCard } from '../power-up-card'

function renderCard(props: { embedded?: boolean } = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const invalidate = vi.spyOn(client, 'invalidateQueries')
  render(
    <QueryClientProvider client={client}>
      <PowerUpCard {...props} />
    </QueryClientProvider>,
  )
  return { invalidate }
}

function mockWorkspace(stage: string) {
  useWorkspaceMock.mockReturnValue({
    workspace: { onboarding: { stage } },
    refreshWorkspace: refreshMock,
  })
}

async function connectWith(key: string) {
  fireEvent.change(screen.getByTestId('power-up-key-input'), {
    target: { value: key },
  })
  fireEvent.click(screen.getByTestId('power-up-connect'))
}

describe('PowerUpCard (US-013)', () => {
  beforeEach(() => {
    postMock.mockReset()
    refreshMock.mockClear()
    useWorkspaceMock.mockReset()
    localStorage.clear()
    sessionStorage.clear()
  })

  it('renders at the powerup stage with the continuation framing', () => {
    mockWorkspace('powerup')
    renderCard()

    expect(screen.getByTestId('power-up-card')).toBeInTheDocument()
    expect(
      screen.getByText(/keep auto running on your business/i),
    ).toBeInTheDocument()
    expect(screen.getByText(/Recommended: OpenRouter/i)).toBeInTheDocument()
    expect(screen.getByTestId('power-up-howto')).toHaveAttribute(
      'href',
      'https://openrouter.ai/keys',
    )
    // PRD-265: the trial is credits now, shown by the header's balance chip, not in this card.
    expect(screen.queryByTestId('power-up-trial')).toBeNull()
    expect(screen.getByTestId('power-up-settings-link')).toHaveAttribute(
      'href',
      '/settings',
    )
  })

  it('does not render outside the powerup stage', () => {
    mockWorkspace('questions')
    renderCard()
    expect(screen.queryByTestId('power-up-card')).toBeNull()
  })

  it('renders embedded regardless of stage (US-014 reuse)', () => {
    mockWorkspace('exhausted' as string)
    renderCard({ embedded: true })
    expect(screen.getByTestId('power-up-card')).toBeInTheDocument()
  })

  it('masks the key input', () => {
    mockWorkspace('powerup')
    renderCard()
    expect(screen.getByTestId('power-up-key-input')).toHaveAttribute(
      'type',
      'password',
    )
  })

  it('success path shows the validated result and the full-catalog line', async () => {
    mockWorkspace('powerup')
    postMock.mockResolvedValueOnce({
      validation: { valid: true, message: 'API key is valid' },
    })
    renderCard()

    await connectWith(FAKE_KEY)

    await waitFor(() =>
      expect(screen.getByTestId('power-up-result')).toHaveTextContent(
        'API key is valid',
      ),
    )
    expect(screen.getByTestId('power-up-result')).toHaveTextContent(
      /full model catalog is unlocked/i,
    )
    // posted to the existing BYOK endpoint with the raw key in the body only
    expect(postMock).toHaveBeenCalledWith('/api/keys', {
      provider: 'openrouter',
      api_key: FAKE_KEY,
    })
    expect(refreshMock).toHaveBeenCalled()
  })

  it('a key that passed reads again what shows an agent\u2019s model, a failed one does not', async () => {
    mockWorkspace('powerup')
    postMock.mockResolvedValueOnce({ validation: { valid: false, message: 'Invalid key' } })
    const failed = renderCard()
    await connectWith(FAKE_KEY)
    await waitFor(() => expect(screen.getByTestId('power-up-result')).toHaveTextContent('Invalid key'))
    expect(failed.invalidate).not.toHaveBeenCalled()
    cleanup()

    postMock.mockResolvedValueOnce({ validation: { valid: true, message: 'API key is valid' } })
    const passed = renderCard()
    await connectWith(FAKE_KEY)
    await waitFor(() =>
      expect(passed.invalidate).toHaveBeenCalledWith({ queryKey: [...CANNOT_RUN_KEY] }),
    )
  })

  it('failure path renders the provider error text in the card', async () => {
    mockWorkspace('powerup')
    postMock.mockResolvedValueOnce({
      validation: { valid: false, message: 'Invalid key: 401 Unauthorized' },
    })
    renderCard()

    await connectWith(FAKE_KEY)

    await waitFor(() =>
      expect(screen.getByTestId('power-up-result')).toHaveTextContent(
        'Invalid key: 401 Unauthorized',
      ),
    )
    expect(screen.getByTestId('power-up-result')).not.toHaveTextContent(
      /unlocked/i,
    )
  })

  it('dismiss keeps chat usable (card unmounts)', () => {
    mockWorkspace('powerup')
    renderCard()
    fireEvent.click(screen.getByTestId('power-up-dismiss'))
    expect(screen.queryByTestId('power-up-card')).toBeNull()
  })

  it('never logs the raw key and never writes it to a client-side store', async () => {
    mockWorkspace('powerup')
    postMock.mockResolvedValueOnce({
      validation: { valid: true, message: 'API key is valid' },
    })
    const spies = (['log', 'info', 'warn', 'error', 'debug'] as const).map((m) =>
      vi.spyOn(console, m).mockImplementation(() => {}),
    )
    renderCard()

    await connectWith(FAKE_KEY)
    await waitFor(() => expect(screen.getByTestId('power-up-result')).toBeInTheDocument())

    // no console call anywhere echoed the key
    for (const spy of spies) {
      for (const call of spy.mock.calls) {
        expect(JSON.stringify(call)).not.toContain(FAKE_KEY)
      }
    }
    // no client-side store holds the key
    const stores = [localStorage, sessionStorage]
    for (const store of stores) {
      for (let i = 0; i < store.length; i++) {
        const k = store.key(i)!
        expect(store.getItem(k) ?? '').not.toContain(FAKE_KEY)
      }
    }
    expect(JSON.stringify(localStorage)).not.toContain(FAKE_KEY)
    expect(JSON.stringify(sessionStorage)).not.toContain(FAKE_KEY)

    spies.forEach((s) => s.mockRestore())
  })

  afterEach(() => vi.restoreAllMocks())
})
