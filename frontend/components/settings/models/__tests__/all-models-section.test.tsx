/**
 * PRD-287 §4.5, section 6 — "All models" on Settings → Models, rendered for real over an apiClient double that
 * answers the catalogue in its wire shape (models-world.ts): it lists the models to read with nothing to choose,
 * a `model` parameter opens that model's details, and one that names nothing listed says so. The card starts closed
 * (PRD-315 1.3): the list is read the first time it is opened and kept from then on, and a link opens the card.
 *
 * Whether a reader's address reaches it at all is the section's call (sections/models), tested there.
 */
import { useState } from 'react'
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), patch: vi.fn(), delete: vi.fn() }))

vi.mock('@/lib/theme-host/api', async (actual) => ({ ...(await actual<object>()), useStepUp: <T,>(action: T): T => action }))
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

import { SEARCH_MODELS, addKeyFor } from '@/components/models/model-copy'
import { NO_KEY_YET } from '@/components/models/reason-words'
import { UNSAVED } from '@/components/shared/fold/fold-copy'
import { resetModelPolicyCache } from '@/hooks/use-model-policy'
import { resetProviderRegistryCache } from '@/hooks/use-provider-registry'
import { AllModelsSection } from '../all-models-section'
import { ALL_MODELS_TITLE } from '../models-copy'
import { modelsRouteAnswer } from './models-world'

const WAIT = { timeout: 3000 }

const SUMMARY = '3 models from 2 providers'

/** The card with its own open state, as the section keeps it. */
function AllModels({ linkedModel, startsOpen }: { linkedModel: string | null; startsOpen: boolean }) {
  const [open, setOpen] = useState(startsOpen)
  return <AllModelsSection linkedModel={linkedModel} summary={SUMMARY} opening={{ open, onOpenChange: setOpen }} />
}

function renderAll(linkedModel: string | null = null, startsOpen = false) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return render(<AllModels linkedModel={linkedModel} startsOpen={startsOpen} />, { wrapper })
}

function header(): HTMLElement {
  return screen.getByRole('button', { name: ALL_MODELS_TITLE })
}

/** A provider's group in the list; throws until it is drawn. */
function groupOf(provider: string) {
  const found = screen.getAllByTestId('model-group').find((element) => element.dataset.provider === provider)
  if (!found) throw new Error(`no group for ${provider}`)
  return within(found)
}

/** The requests for the list the card draws. */
function listRequests(): number {
  return api.get.mock.calls.filter(([path]) => String(path).startsWith('/api/marketplace/llm/catalog')).length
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
  it('starts closed with how many models there are, and reads no list until it is opened', async () => {
    renderAll()
    expect(header()).toHaveAttribute('aria-expanded', 'false')
    expect(screen.getByTestId('card-summary')).toHaveTextContent(SUMMARY)
    expect(listRequests()).toBe(0)
    fireEvent.click(header())
    await waitFor(() => expect(screen.getAllByTestId('model-row').length).toBe(2), WAIT)
    expect(listRequests()).toBeGreaterThan(0)
  })

  it('keeps the list and what was searched for when it is closed and opened again', async () => {
    renderAll(null, true)
    await waitFor(() => expect(screen.getAllByTestId('model-row').length).toBe(2), WAIT)
    fireEvent.change(screen.getByLabelText(SEARCH_MODELS), { target: { value: 'hai' } })
    fireEvent.click(header())
    expect(header()).toHaveAttribute('aria-expanded', 'false')
    fireEvent.click(header())
    expect(screen.getByLabelText(SEARCH_MODELS)).toHaveValue('hai')
  })

  it('lists the models to read, with nothing to choose', async () => {
    renderAll(null, true)
    const all = await waitFor(() => screen.getByTestId('all-models'), WAIT)
    await waitFor(() => expect(within(all).getAllByTestId('model-row').length).toBe(2), WAIT)
    expect(within(all).queryByRole('button', { name: 'Claude Sonnet' })).toBeNull()
    expect(within(all).queryByRole('checkbox')).toBeNull()
  })

  it('says a provider has no key yet once its group is opened, and does not send the person to Settings', async () => {
    renderAll(null, true)
    const openai = await waitFor(() => groupOf('openai'), WAIT)
    expect(openai.queryByTestId('closed-group-info')).toBeNull()
    fireEvent.click(openai.getByRole('button', { expanded: false }))
    expect(openai.getByTestId('closed-group-info')).toHaveTextContent(NO_KEY_YET)
    expect(openai.getByTestId('closed-group-info')).not.toHaveTextContent('in Settings')
  })

  it('says a key typed in "Add a key" is not saved, open or closed, until it is taken out', async () => {
    renderAll(null, true)
    const openai = await waitFor(() => groupOf('openai'), WAIT)
    fireEvent.click(openai.getByRole('button', { expanded: false }))
    fireEvent.click(openai.getByRole('button', { name: addKeyFor('OpenAI') }))
    expect(screen.queryByTestId('unsaved-chip')).toBeNull()
    fireEvent.change(await screen.findByLabelText(/^API Key/), { target: { value: 'typed-value' } })
    expect(screen.getByTestId('unsaved-chip')).toHaveTextContent(UNSAVED)

    fireEvent.click(screen.getByRole('button', { name: new RegExp(`^${ALL_MODELS_TITLE}`) }))
    expect(screen.getByTestId('unsaved-chip')).toBeVisible()
    fireEvent.click(screen.getByRole('button', { name: new RegExp(`^${ALL_MODELS_TITLE}`) }))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByTestId('unsaved-chip')).toBeNull())
  })

  it('a `model` parameter opens that model’s details', async () => {
    renderAll('anthropic:claude-haiku')
    const all = await waitFor(() => screen.getByTestId('all-models'), WAIT)
    const details = await waitFor(() => within(all).getByTestId('model-details'), WAIT)
    expect(details.textContent).toContain('Claude Haiku')
    expect(within(details).queryByRole('button', { name: /choose this model/i })).toBeNull()
  })

  it('a `model` parameter opens the card once: closing it stays closed', async () => {
    renderAll('anthropic:claude-haiku')
    await waitFor(() => expect(screen.getByTestId('model-details')).toBeInTheDocument(), WAIT)
    expect(header()).toHaveAttribute('aria-expanded', 'true')
    fireEvent.click(header())
    expect(header()).toHaveAttribute('aria-expanded', 'false')
  })

  it('no `model` parameter opens no details', async () => {
    renderAll(null, true)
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
