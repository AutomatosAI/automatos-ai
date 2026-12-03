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
import { ALLOWED_MODELS_MAX } from '../allowed-models-field'
import { ModelMultiPicker, toggledRoutes } from '../model-multi-picker'
import type { ModelRoute } from '../model-types'
import { scopedGroups } from '../pick-scope'
import { HAIKU, QUARANTINED, SONNET, routeAnswer, setWorld } from './catalog-world'
import { ANTHROPIC, answer, model } from './model-fixtures'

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

  it('an allowed-models list stops at the most the backend takes', () => {
    expect(ALLOWED_MODELS_MAX).toBe(200)
    const full: ModelRoute[] = Array.from({ length: ALLOWED_MODELS_MAX }, (_unused, n) => ({ model_id: `m${n}`, provider: 'anthropic' }))
    expect(toggledRoutes(full, HAIKU, ALLOWED_MODELS_MAX)).toEqual(full)
  })
})

describe('adding to a list: the owner limit (US-401)', () => {
  const OUTSIDE = model({
    model_id: 'claude-out', display_name: 'Claude Out', choosable: false,
    not_choosable_reason: { code: 'outside_limit', message: 'This workspace is limited to chosen models, and claude-out on Anthropic is not on its list.' },
  })

  function renderAdding(tickableReason: string | null) {
    api.get.mockImplementation((path: string) => (path.startsWith('/api/marketplace/llm/catalog')
      ? Promise.resolve(answer([SONNET, OUTSIDE, QUARANTINED], [ANTHROPIC]))
      : routeAnswer(path)))
    const onChange = vi.fn()
    const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
    const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
    render(
      <ModelMultiPicker purpose="list" label="Models to add" value={[]} onChange={onChange}
        hide={[{ model_id: SONNET.model_id, provider: 'anthropic' }]} tickableReason={tickableReason} />,
      { wrapper },
    )
    return onChange
  }

  it('leaves out the models already on the list, and ticks one outside the limit', async () => {
    const onChange = renderAdding('outside_limit')
    const outside = await tick('Claude Out')
    expect(screen.queryByRole('checkbox', { name: 'Claude Sonnet' })).toBeNull()
    expect(outside).not.toBeDisabled()
    expect(await tick('Claude Old')).toBeDisabled()
    fireEvent.click(outside)
    expect(onChange).toHaveBeenLastCalledWith([{ model_id: 'claude-out', provider: 'anthropic' }])
  })

  it('without the tickable reason, a model outside the limit stays barred', async () => {
    renderAdding(null)
    expect(await tick('Claude Out')).toBeDisabled()
  })

  it('scopedGroups counts the hidden models out of their group', () => {
    const groups = [{ provider: 'anthropic', label: 'Anthropic', callable: true, info: ANTHROPIC, models: [SONNET, HAIKU], count: 5, unloaded: 3 }]
    const [scoped] = scopedGroups(groups, { hide: [{ model_id: SONNET.model_id, provider: 'anthropic' }], tickableReason: null })
    expect(scoped.models.map((row) => row.model_id)).toEqual([HAIKU.model_id])
    expect(scoped.count).toBe(4)
    expect(scoped.unloaded).toBe(3)
  })
})
