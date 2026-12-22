/**
 * PRD-285 US-203, PRD-315 1.4: "Where model calls go", a read-only list in Settings -> Models: one line per caller
 * with the model it uses now, and a link to the card that changes it, or the server's configuration.
 */
import React from 'react'
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { cleanup, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const api = vi.hoisted(() => ({ get: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { SET_BY_SERVER, SET_FOR_THE_INSTALL, WhereCallsGoCard } from '../WhereCallsGoCard'

const KEYS = ['orchestrator', 'heartbeat', 'chat', 'agents', 'memory', 'embeddings', 'voice', 'tools']

const CALLERS = KEYS.map((key, i) => ({
  key,
  label: `Caller ${i + 1} label`,
  provider: 'anthropic',
  provider_label: 'Anthropic',
  model: `model-${i + 1}`,
  on_own_server: false,
  set_by: `the setting ${i + 1}`,
  setting: { category: 'system_llm', key: 'model' },
  state: 'on',
}))

const OWN_HOST = { configured: true, host: 'http://10.0.0.5:8000' }

function payload(overrides: { own?: any; callers?: any[] } = {}) {
  return { own_server: overrides.own ?? OWN_HOST, callers: overrides.callers ?? CALLERS }
}

function withCaller(index: number, change: Record<string, unknown>) {
  return CALLERS.map((c, i) => (i === index ? { ...c, ...change } : c))
}

function renderCard(installCards = true) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const view = render(
    <QueryClientProvider client={client}>
      <WhereCallsGoCard installCards={installCards} />
    </QueryClientProvider>,
  )
  return { client, view }
}

// A block body: a function returned from beforeEach is run by vitest as the test's teardown, and
// mockReset() returns the mock itself, so `() => api.get.mockReset()` would call the mock once more
// after each test (a rejected promise in a test that mocks a refusal).
beforeEach(() => {
  api.get.mockReset()
})
afterEach(cleanup)

describe('WhereCallsGoCard (PRD-285 US-203)', () => {
  it('shows the eight callers in the order sent, each with its label, its model and where to change it', async () => {
    api.get.mockResolvedValue(payload())
    renderCard()
    await screen.findByText('Caller 1 label')
    const items = screen.getAllByRole('listitem')
    expect(items).toHaveLength(8)
    items.forEach((item, i) => {
      expect(within(item).getByText(`Caller ${i + 1} label`)).toBeInTheDocument()
      expect(within(item).getByRole('link', { name: 'Change in System model' })).toBeInTheDocument()
      expect(within(item).getByText(`Anthropic · model-${i + 1}`)).toBeInTheDocument()
    })
    expect(api.get).toHaveBeenCalledWith('/api/models/where-calls-go')
  })

  it.each([
    [{ category: 'orchestrator_llm', key: 'model' }, 'Change in Platform default for Auto', '#setting-orchestrator_llm.model'],
    [{ category: 'embeddings', key: 'model' }, 'Change in Embeddings', '#setting-embeddings.model'],
    [{ category: 'embeddings', key: 'rerank_model' }, 'Change in Reranking', '#setting-embeddings.rerank_model'],
    [{ category: 'memory', key: 'distill_model' }, 'Change in Advanced', '#setting-memory.distill_model'],
  ])('links the setting %o to the card that holds it', async (setting, words, href) => {
    api.get.mockResolvedValue(payload({ callers: withCaller(0, { setting }) }))
    renderCard()
    await screen.findByText('Caller 1 label')
    const first = within(screen.getByTestId('where-calls-go-orchestrator'))
    expect(first.getByRole('link', { name: words })).toHaveAttribute('href', href)
  })

  it('says a caller the server sets has no card to change it in, and never prints the raw name', async () => {
    api.get.mockResolvedValue(payload({ callers: withCaller(6, { setting: null, set_by: 'SOME_ENV_NAME' }) }))
    renderCard()
    const voice = await screen.findByTestId('where-calls-go-voice')
    expect(voice).toHaveTextContent(SET_BY_SERVER)
    expect(within(voice).queryByRole('link')).toBeNull()
    expect(screen.queryByText(/SOME_ENV_NAME/)).toBeNull()
  })

  it('links to no card a person cannot see: it says the install sets it', async () => {
    api.get.mockResolvedValue(payload())
    renderCard(false)
    expect(await screen.findByTestId('where-calls-go-chat')).toHaveTextContent(SET_FOR_THE_INSTALL)
    expect(screen.queryByRole('link')).toBeNull()
  })

  it('a server from before `setting` still lists its callers, with nothing said about changing them', async () => {
    api.get.mockResolvedValue(payload({ callers: withCaller(0, { setting: undefined }) }))
    renderCard()
    const first = await screen.findByTestId('where-calls-go-orchestrator')
    expect(first).toHaveTextContent('Caller 1 label: Anthropic · model-1.')
    expect(within(first).queryByRole('link')).toBeNull()
    expect(first).not.toHaveTextContent(SET_BY_SERVER)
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

  it('reads Refused by the model lock for refused and Could not be read for unreadable', async () => {
    const callers = withCaller(0, { state: 'refused' }).map((c, i) =>
      i === 1 ? { ...c, state: 'unreadable', provider: null, provider_label: null, model: null } : c,
    )
    api.get.mockResolvedValue(payload({ callers }))
    renderCard()
    await screen.findByText('Caller 1 label')
    expect(
      within(screen.getByTestId('where-calls-go-orchestrator')).getByText("Refused by this install's model lock"),
    ).toBeInTheDocument()
    expect(within(screen.getByTestId('where-calls-go-heartbeat')).getByText('Could not be read')).toBeInTheDocument()
    expect(screen.getAllByRole('listitem')).toHaveLength(8)
  })

  it('renders nothing at all on a 403', async () => {
    api.get.mockRejectedValue(
      Object.assign(new Error('Only a system admin can see where model calls go.'), { status: 403 }),
    )
    const { view } = renderCard()
    await waitFor(() => expect(api.get).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(view.container).toBeEmptyDOMElement())
    expect(screen.queryByText('Where model calls go')).toBeNull()
    expect(screen.queryByText('Only a system admin can see where model calls go.')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull()
  })

  it('keeps its message and Retry on any other error', async () => {
    api.get.mockRejectedValue(Object.assign(new Error('Where model calls go could not be read just now.'), { status: 500 }))
    renderCard()
    expect(await screen.findByText('Failed to load where model calls go.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument()
  })

  it('does not request again on a re-render', async () => {
    api.get.mockResolvedValue(payload())
    const { client, view } = renderCard()
    await screen.findByText('Caller 1 label')
    view.rerender(
      <QueryClientProvider client={client}>
        <WhereCallsGoCard installCards />
      </QueryClientProvider>,
    )
    await waitFor(() => expect(screen.getAllByRole('listitem')).toHaveLength(8))
    expect(api.get).toHaveBeenCalledTimes(1)
  })
})
