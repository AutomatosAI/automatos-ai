/**
 * PRD-222 US-013 — the power-up card.
 *
 * Renders at the powerup stage (and embedded for US-014's exhausted banner),
 * takes a masked key, posts it to the existing BYOK endpoint, and renders the
 * live validation result in-flow — success (full catalog unlocked) or the
 * provider's own error. Dismiss leaves chat usable. The raw key is masked, never
 * logged, and never written to a client-side store.
 *
 * PRD-287 D12: the power-up is the shared key card (components/models/key-card), which saves through the shared
 * key save (`useAddApiKey`, a react-query mutation), so each render has a QueryClient. Every assertion is the
 * card's from before.
 *
 * Pure/mocked — apiClient, the workspace provider, and next/link are stubbed.
 */
import type { ReactElement } from 'react'
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

// Obviously-fake key (gitleaks-safe) — never a real credential format.
const FAKE_KEY = 'sk-or-FAKEKEY-not-a-real-key-000000'

const { postMock, refreshMock, useWorkspaceMock } = vi.hoisted(() => ({
  postMock: vi.fn(),
  refreshMock: vi.fn(async () => {}),
  useWorkspaceMock: vi.fn(),
}))

vi.mock('@/lib/theme-host/api', async (actual) => ({ ...(await actual<object>()), useStepUp: <T,>(action: T): T => action }))
vi.mock('@/lib/api-client', () => ({ apiClient: { post: postMock } }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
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

import { PowerUpCard } from '../power-up-card'

function renderWithClient(ui: ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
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
    renderWithClient(<PowerUpCard />)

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
    // PRD-293 §4.3: the link names Settings → Models and opens that section's own address.
    expect(screen.getByTestId('power-up-settings-link')).toHaveAttribute(
      'href',
      '/settings/models',
    )
    expect(screen.getByTestId('power-up-settings-link')).toHaveTextContent('Prefer Settings → Models?')
  })

  it('does not render outside the powerup stage', () => {
    mockWorkspace('questions')
    renderWithClient(<PowerUpCard />)
    expect(screen.queryByTestId('power-up-card')).toBeNull()
  })

  it('renders embedded regardless of stage (US-014 reuse)', () => {
    mockWorkspace('exhausted' as string)
    renderWithClient(<PowerUpCard embedded />)
    expect(screen.getByTestId('power-up-card')).toBeInTheDocument()
  })

  it('masks the key input', () => {
    mockWorkspace('powerup')
    renderWithClient(<PowerUpCard />)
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
    renderWithClient(<PowerUpCard />)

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

  it('failure path renders the provider error text in the card', async () => {
    mockWorkspace('powerup')
    postMock.mockResolvedValueOnce({
      validation: { valid: false, message: 'Invalid key: 401 Unauthorized' },
    })
    renderWithClient(<PowerUpCard />)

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
    renderWithClient(<PowerUpCard />)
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
    renderWithClient(<PowerUpCard />)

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
