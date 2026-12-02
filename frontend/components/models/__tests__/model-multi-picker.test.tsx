/**
 * PRD-287 US-302 — the several-at-once form: the popup's list with tick boxes and an optional
 * maximum, returning a list of `{ model_id, provider }` (the cost comparison takes up to four).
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
import { ModelMultiPicker, toggledRoutes } from '../model-multi-picker'
import type { ModelRoute } from '../model-types'
import { HAIKU, QUARANTINED, SONNET, routeAnswer, setWorld } from './catalog-world'

const WAIT = { timeout: 3000 }

function Comparison({ max, onChange }: { max: number | null; onChange: (routes: ModelRoute[]) => void }) {
  const [routes, setRoutes] = useState<ModelRoute[]>([])
  const change = (next: ModelRoute[]) => {
    setRoutes(next)
    onChange(next)
  }
  return <ModelMultiPicker purpose="list" label="Models to compare" value={routes} onChange={change} max={max} />
}

function renderPicker(max: number | null) {
  const onChange = vi.fn()
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  render(<Comparison max={max} onChange={onChange} />, { wrapper })
  return onChange
}

async function tick(name: string): Promise<HTMLElement> {
  return screen.findByRole('checkbox', { name }, WAIT)
}

beforeEach(() => {
  setWorld({})
  resetProviderRegistryCache()
  api.get.mockReset()
  api.get.mockImplementation(routeAnswer)
})

afterEach(cleanup)

describe('ModelMultiPicker', () => {
  it('ticks and unticks, returning the routes chosen', async () => {
    const onChange = renderPicker(null)
    fireEvent.click(await tick('Claude Sonnet'))
    expect(onChange).toHaveBeenLastCalledWith([{ model_id: 'claude-sonnet', provider: 'anthropic' }])
    fireEvent.click(await tick('Claude Haiku'))
    expect(onChange).toHaveBeenLastCalledWith([
      { model_id: 'claude-sonnet', provider: 'anthropic' },
      { model_id: 'claude-haiku', provider: 'anthropic' },
    ])
    fireEvent.click(await tick('Claude Sonnet'))
    expect(onChange).toHaveBeenLastCalledWith([{ model_id: 'claude-haiku', provider: 'anthropic' }])
    expect(within(screen.getByTestId('chosen-models')).getByText('claude-haiku')).toBeInTheDocument()
  })

  it('stops at the maximum: the other boxes cannot be ticked, the ticked one can be taken off', async () => {
    renderPicker(1)
    fireEvent.click(await tick('Claude Sonnet'))
    await waitFor(() => expect(screen.getByTestId('chosen-count')).toHaveTextContent('1 of 1 chosen'), WAIT)
    expect(await tick('Claude Haiku')).toBeDisabled()
    expect(await tick('Claude Sonnet')).not.toBeDisabled()
  })

  it('never ticks a model that cannot be chosen', async () => {
    renderPicker(null)
    expect(await tick('Claude Old')).toBeDisabled()
  })

  it('toggledRoutes keeps the list unchanged past the maximum or for a barred model', () => {
    const chosen: ModelRoute[] = [{ model_id: SONNET.model_id, provider: 'anthropic' }]
    expect(toggledRoutes(chosen, HAIKU, 1)).toEqual(chosen)
    expect(toggledRoutes([], QUARANTINED, null)).toEqual([])
    expect(toggledRoutes(chosen, HAIKU, 4)).toEqual([...chosen, { model_id: HAIKU.model_id, provider: 'anthropic' }])
  })
})
