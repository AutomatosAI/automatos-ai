/**
 * PRD-285 US-203: "Where model calls go", a read-only list in Settings -> Model keys.
 */
import React from 'react'
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { cleanup, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const api = vi.hoisted(() => ({ get: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { WhereCallsGoCard } from '../WhereCallsGoCard'

const KEYS = ['orchestrator', 'heartbeat', 'chat', 'agents', 'memory', 'embeddings', 'voice', 'tools']

const CALLERS = KEYS.map((key, i) => ({
  key,
  label: `Caller ${i + 1} label`,
  provider: 'anthropic',
  provider_label: 'Anthropic',
  model: `model-${i + 1}`,
  on_own_server: false,
  set_by: `the setting ${i + 1}`,
  state: 'on',
}))

const OWN_HOST = { configured: true, host: 'http://10.0.0.5:8000' }

function payload(overrides: { own?: any; callers?: any[] } = {}) {
  return { own_server: overrides.own ?? OWN_HOST, callers: overrides.callers ?? CALLERS }
}

function withCaller(index: number, change: Record<string, unknown>) {
  return CALLERS.map((c, i) => (i === index ? { ...c, ...change } : c))
}

function renderCard() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const view = render(
    <QueryClientProvider client={client}>
      <WhereCallsGoCard />
    </QueryClientProvider>,
  )
  return { client, view }
}

beforeEach(() => api.get.mockReset())
afterEach(cleanup)

describe('WhereCallsGoCard (PRD-285 US-203)', () => {
  it('shows the eight callers in the order sent, with label and set_by as sent', async () => {
    api.get.mockResolvedValue(payload())
    renderCard()
    await screen.findByText('Caller 1 label')
    const items = screen.getAllByRole('listitem')
    expect(items).toHaveLength(8)
    items.forEach((item, i) => {
      expect(within(item).getByText(`Caller ${i + 1} label`)).toBeInTheDocument()
      expect(within(item).getByText(`To change it: the setting ${i + 1}`)).toBeInTheDocument()
      expect(within(item).getByText(`Anthropic · model-${i + 1}`)).toBeInTheDocument()
    })
    expect(api.get).toHaveBeenCalledWith('/api/models/where-calls-go')
  })

  it('marks only the caller on your own server', async () => {
    api.get.mockResolvedValue(payload({ callers: withCaller(2, { on_own_server: true }) }))
    renderCard()
    await screen.findByText('Caller 3 label')
    expect(screen.getAllByText('On your own server')).toHaveLength(1)
    expect(
      within(screen.getByTestId('where-calls-go-chat')).getByText('On your own server'),
    ).toBeInTheDocument()
    expect(within(screen.getByTestId('where-calls-go-orchestrator')).queryByText('On your own server')).toBeNull()
  })

  it('reads Not set for not_set and Off for off', async () => {
    const callers = withCaller(0, { state: 'not_set', provider: null, provider_label: null, model: null }).map(
      (c, i) => (i === 1 ? { ...c, state: 'off' } : c),
    )
    api.get.mockResolvedValue(payload({ callers }))
    renderCard()
    await screen.findByText('Caller 1 label')
    expect(within(screen.getByTestId('where-calls-go-orchestrator')).getByText('Not set')).toBeInTheDocument()
    expect(within(screen.getByTestId('where-calls-go-heartbeat')).getByText('Off')).toBeInTheDocument()
  })

  it('shows the host when one is sent', async () => {
    api.get.mockResolvedValue(payload())
    renderCard()
    expect(await screen.findByText('Your own model server: http://10.0.0.5:8000')).toBeInTheDocument()
  })

  it('says the server is set up when configured and no host is sent', async () => {
    api.get.mockResolvedValue(payload({ own: { configured: true, host: null } }))
    renderCard()
    expect(await screen.findByText('Your own model server is set up')).toBeInTheDocument()
  })

  it('says no server is set when it is not configured', async () => {
    api.get.mockResolvedValue(payload({ own: { configured: false, host: null } }))
    renderCard()
    expect(await screen.findByText('No model server is set for this install')).toBeInTheDocument()
  })

  it('shows a 403 detail as sent', async () => {
    api.get.mockRejectedValue(Object.assign(new Error('You need the settings permission to see this.'), { status: 403 }))
    renderCard()
    expect(await screen.findByText('You need the settings permission to see this.')).toBeInTheDocument()
    expect(screen.queryByRole('listitem')).toBeNull()
  })

  it('does not request again on a re-render', async () => {
    api.get.mockResolvedValue(payload())
    const { client, view } = renderCard()
    await screen.findByText('Caller 1 label')
    view.rerender(
      <QueryClientProvider client={client}>
        <WhereCallsGoCard />
      </QueryClientProvider>,
    )
    await waitFor(() => expect(screen.getAllByRole('listitem')).toHaveLength(8))
    expect(api.get).toHaveBeenCalledTimes(1)
  })
})
