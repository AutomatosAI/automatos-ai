/**
 * PRD-287 §4.5, section 6 — "All models" on Settings → Models, rendered for real over an apiClient double that
 * answers the catalogue in its wire shape (models-world.ts): it lists the models to read with nothing to choose,
 * a `model` parameter opens that model's details, and one that names nothing listed says so.
 *
 * Whether a reader's address reaches it at all is the section's call (sections/models), tested there.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), patch: vi.fn(), delete: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', role: 'owner' }, isLoading: false }),
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', role: 'owner' }, isLoading: false }),
}))
vi.mock('@/contexts/role-context', () => ({
  useSystemRole: () => ({ isAdmin: false, systemRole: 'user', isLoading: false }),
  useSystemRoleOptional: () => ({ isAdmin: false, systemRole: 'user', isLoading: false }),
}))
vi.mock('next/navigation', () => ({
  useSearchParams: () => new URLSearchParams(),
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
  usePathname: () => '/settings/models',
}))
vi.mock('@/components/models/model-popup', () => ({ ModelPopup: () => null }))

import { resetModelPolicyCache } from '@/hooks/use-model-policy'
import { resetProviderRegistryCache } from '@/hooks/use-provider-registry'
import { AllModelsSection } from '../all-models-section'
import { modelsRouteAnswer } from './models-world'

const WAIT = { timeout: 3000 }

function renderAll(linkedModel: string | null = null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return render(<AllModelsSection linkedModel={linkedModel} />, { wrapper })
}

beforeEach(() => {
  resetProviderRegistryCache()
  resetModelPolicyCache()
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
  Object.values(api).forEach((fn) => fn.mockReset())
  api.get.mockImplementation(modelsRouteAnswer)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('All models', () => {
  it('lists the models to read, with nothing to choose', async () => {
    renderAll()
    const all = await waitFor(() => screen.getByTestId('all-models'), WAIT)
    await waitFor(() => expect(within(all).getAllByTestId('model-row').length).toBe(2), WAIT)
    expect(within(all).queryByRole('button', { name: 'Claude Sonnet' })).toBeNull()
    expect(within(all).queryByRole('checkbox')).toBeNull()
  })

  it('a `model` parameter opens that model’s details', async () => {
    renderAll('anthropic:claude-haiku')
    const all = await waitFor(() => screen.getByTestId('all-models'), WAIT)
    const details = await waitFor(() => within(all).getByTestId('model-details'), WAIT)
    expect(details.textContent).toContain('Claude Haiku')
    expect(within(details).queryByRole('button', { name: /choose this model/i })).toBeNull()
  })

  it('no `model` parameter opens no details', async () => {
    renderAll(null)
    const all = await waitFor(() => screen.getByTestId('all-models'), WAIT)
    await waitFor(() => expect(within(all).getAllByTestId('model-row').length).toBe(2), WAIT)
    await expect(waitFor(() => within(all).getByTestId('model-details'), { timeout: 1000 })).rejects.toThrow()
    expect(screen.queryByTestId('linked-model-missing')).toBeNull()
  })

  it('a `model` parameter that names nothing listed says so', async () => {
    renderAll('anthropic:claude-gone')
    await waitFor(() => expect(screen.getByTestId('linked-model-missing')).toBeInTheDocument(), WAIT)
    expect(screen.queryByTestId('model-details')).toBeNull()
  })
})
