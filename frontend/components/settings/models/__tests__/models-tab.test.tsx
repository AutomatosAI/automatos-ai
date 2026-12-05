/**
 * PRD-287 US-304 — Settings → Models, rendered for real over an apiClient double that answers its reads in
 * their wire shapes (models-world.ts): the sections a member, an owner and a system admin see; a provider
 * block's key state, who pays and count; keys kept to the install; Update list; the default model's save
 * and reset; and a `model` parameter that opens that model in All models.
 *
 * The closed field is a stand-in here (it has its own tests in components/models): it shows what it is
 * given and hands back a pick.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), patch: vi.fn(), delete: vi.fn() }))
const who = vi.hoisted(() => ({ role: 'owner', systemAdmin: false }))
const nav = vi.hoisted(() => ({ search: 'tab=models' }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', role: who.role }, isLoading: false }),
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', role: who.role }, isLoading: false }),
}))
vi.mock('@/contexts/role-context', () => ({
  useSystemRole: () => ({ isAdmin: who.systemAdmin, systemRole: who.systemAdmin ? 'super_admin' : 'user', isLoading: false }),
  useSystemRoleOptional: () => ({ isAdmin: who.systemAdmin, systemRole: who.systemAdmin ? 'super_admin' : 'user', isLoading: false }),
}))
vi.mock('next/navigation', () => ({
  useSearchParams: () => new URLSearchParams(nav.search),
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
  usePathname: () => '/settings',
}))
// "Where model calls go" has its own tests; the deployment form's popup is the model popup's.
vi.mock('../../WhereCallsGoCard', () => ({ WhereCallsGoCard: () => null }))
vi.mock('@/components/models/model-popup', () => ({ ModelPopup: () => null }))
vi.mock('@/components/models/model-field', () => ({
  ModelField: ({ label, value, onChange, followsInstallDefault, disabled }: {
    label: string
    value: { model_id: string | null }
    onChange: (modelId: string, provider: string) => void
    followsInstallDefault?: boolean
    disabled?: boolean
  }) => (
    <button type="button" data-testid="model-field" data-model={value.model_id ?? ''} data-follows={String(Boolean(followsInstallDefault))}
      disabled={disabled} onClick={() => onChange('claude-opus', 'anthropic')}>
      {label}
    </button>
  ),
}))

import { whoPaysLabel } from '@/components/models/model-copy'
import { resetModelPolicyCache } from '@/hooks/use-model-policy'
import { resetProviderRegistryCache } from '@/hooks/use-provider-registry'
import { ModelsTab } from '../models-tab'
import { ASK_FOR_A_KEY, KEYS_KEPT_BY_INSTALL, RESET_TO_INSTALL, UPDATE_LIST, usableSummary } from '../models-copy'
import { INSTALL_DEFAULT, NOBODY_STOPPED, modelsRouteAnswer, setModelsWorld } from './models-world'

const WAIT = { timeout: 3000 }

function renderTab({ readOnly = false }: { readOnly?: boolean } = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return render(<ModelsTab readOnly={readOnly} />, { wrapper })
}

function block(provider: string): Promise<HTMLElement> {
  return waitFor(() => {
    const found = screen.queryAllByTestId('provider-block').find((element) => element.getAttribute('data-provider') === provider)
    if (!found) throw new Error(`no block for ${provider}`)
    return found
  }, WAIT)
}

async function settled(): Promise<void> {
  await waitFor(() => expect(screen.getByTestId('models-usable')).toBeInTheDocument(), WAIT)
  await waitFor(() => expect(screen.getByTestId('model-field')).toBeInTheDocument(), WAIT)
  await block('openai')
}

beforeEach(() => {
  who.role = 'owner'
  who.systemAdmin = false
  nav.search = 'tab=models'
  setModelsWorld({})
  resetProviderRegistryCache()
  resetModelPolicyCache()
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
  Object.values(api).forEach((fn) => fn.mockReset())
  api.get.mockImplementation(modelsRouteAnswer)
  api.post.mockResolvedValue({})
  api.put.mockResolvedValue({})
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('the sections each person sees', () => {
  it('a member reads every section, changes nothing and is told to ask for a key', async () => {
    who.role = 'editor'
    renderTab()
    await settled()

    expect(screen.getByTestId('models-usable').textContent).toContain(usableSummary(3, 2))
    expect(screen.getByTestId('model-field')).toBeDisabled()
    expect(screen.getByTestId('default-model-managers-only')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: RESET_TO_INSTALL })).toBeNull()
    expect(screen.getByTestId('providers-card')).toBeInTheDocument()
    expect(screen.getByTestId('all-models')).toBeInTheDocument()

    const openai = await block('openai')
    expect(within(openai).getByTestId('ask-for-a-key').textContent).toBe(ASK_FOR_A_KEY)
    expect(within(openai).queryByRole('button', { name: /add a key for/i })).toBeNull()
    expect(screen.queryByTitle('Replace key')).toBeNull()
    expect(screen.queryByTestId('azure-deployments-workspace')).toBeNull()
    expect(screen.queryByTestId('azure-deployments-install')).toBeNull()
    expect(screen.queryByTestId('models-admin-line')).toBeNull()
  })

  it('an owner changes the default, adds and replaces keys and names Azure deployments, without the admin parts', async () => {
    renderTab()
    await settled()

    expect(screen.getByTestId('model-field')).not.toBeDisabled()
    expect(screen.getByRole('button', { name: RESET_TO_INSTALL })).toBeInTheDocument()
    const openai = await block('openai')
    expect(within(openai).getByRole('button', { name: 'Add a key for OpenAI' })).toBeInTheDocument()
    expect(within(openai).queryByTestId('ask-for-a-key')).toBeNull()
    expect(within(await block('anthropic')).getByTitle('Replace key')).toBeInTheDocument()
    await waitFor(() => expect(screen.getByTestId('azure-deployments-workspace')).toBeInTheDocument(), WAIT)
    expect(screen.queryByTestId('azure-deployments-install')).toBeNull()
    expect(screen.queryByTestId('models-admin-line')).toBeNull()
    expect(screen.queryByRole('button', { name: /update the list for/i })).toBeNull()
  })

  it('a system admin also reads when the list was updated, updates it, and sees the install’s deployments', async () => {
    who.systemAdmin = true
    renderTab()
    await settled()

    const adminLine = screen.getByTestId('models-admin-line')
    expect(within(adminLine).getByTestId('models-last-updated').textContent).toContain('List last updated')
    expect(within(await block('anthropic')).getByRole('button', { name: 'Update the list for Anthropic' })).toBeInTheDocument()
    expect(within(await block('openai')).queryByRole('button', { name: /update the list for/i })).toBeNull()
    await waitFor(() => expect(screen.getByTestId('azure-deployments-install')).toBeInTheDocument(), WAIT)

    fireEvent.click(within(adminLine).getByRole('button', { name: UPDATE_LIST }))
    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/marketplace/llm/sync/anthropic'), WAIT)
    expect(api.post).toHaveBeenCalledTimes(1)
  })
})

describe('a provider block', () => {
  it('shows how many models, who pays and the state of the key, and the endpoint saved with Azure’s key', async () => {
    renderTab()
    const anthropic = await block('anthropic')
    await waitFor(() => expect(within(anthropic).getByTestId('provider-facts')).toBeInTheDocument(), WAIT)

    expect(within(anthropic).getByTestId('provider-facts').textContent).toBe(`2 models · ${whoPaysLabel('own_key')} · Key works`)
    const openai = await block('openai')
    expect(within(openai).getByTestId('provider-facts').textContent).toContain('40 models')
    expect(within(openai).getByTestId('provider-facts').textContent).toContain('No key for this provider.')
    expect(within(await block('azure')).getByTestId('key-address').textContent).toBe('Endpoint: https://example-resource.openai.azure.com')
  })

  it('where the install keeps keys to itself, nobody is offered Add key or Replace and the card says so', async () => {
    setModelsWorld({ workspaceKeys: false })
    renderTab()
    await waitFor(() => expect(screen.getByTestId('keys-kept-by-install').textContent).toBe(KEYS_KEPT_BY_INSTALL), WAIT)

    const openai = await block('openai')
    expect(within(openai).queryByRole('button', { name: /add a key for/i })).toBeNull()
    expect(within(openai).queryByTestId('ask-for-a-key')).toBeNull()
    expect(screen.queryByTitle('Replace key')).toBeNull()
  })
})

describe('the default model', () => {
  it('saves a pick as Auto’s model, sending only the pair', async () => {
    renderTab()
    await settled()
    await waitFor(() => expect(screen.getByTestId('model-field')).toHaveAttribute('data-model', 'claude-sonnet'), WAIT)

    fireEvent.click(screen.getByTestId('model-field'))
    await waitFor(() => expect(api.put).toHaveBeenCalledWith('/api/workspaces/current/orchestrator', {
      llm: { provider: 'anthropic', model_id: 'claude-opus' },
    }), WAIT)
  })

  it('resets to the install’s default', async () => {
    renderTab()
    await settled()
    const reset = screen.getByRole('button', { name: RESET_TO_INSTALL })
    await waitFor(() => expect(reset).not.toBeDisabled(), WAIT)
    expect(screen.getByTestId('model-field')).toHaveAttribute('data-follows', 'false')

    fireEvent.click(reset)
    await waitFor(() => expect(api.put).toHaveBeenCalledWith('/api/workspaces/current/orchestrator', { llm: INSTALL_DEFAULT }), WAIT)
  })

  it('says it follows the install’s default when the read says so, and offers no reset', async () => {
    setModelsWorld({ autoModel: INSTALL_DEFAULT, follows: true })
    renderTab()
    await settled()

    await waitFor(() => expect(screen.getByTestId('model-field')).toHaveAttribute('data-follows', 'true'), WAIT)
    expect(screen.getByRole('button', { name: RESET_TO_INSTALL })).toBeDisabled()
  })

  it('the default’s own model, chosen on purpose, does not read as following it', async () => {
    setModelsWorld({ autoModel: INSTALL_DEFAULT, follows: false })
    renderTab()
    await settled()
    await waitFor(() => expect(screen.getByTestId('model-field')).toHaveAttribute('data-model', INSTALL_DEFAULT.model_id), WAIT)

    expect(screen.getByTestId('model-field')).toHaveAttribute('data-follows', 'false')
    await waitFor(() => expect(screen.getByRole('button', { name: RESET_TO_INSTALL })).not.toBeDisabled(), WAIT)
  })
})

describe('All models', () => {
  it('lists the models to read, with nothing to choose', async () => {
    renderTab()
    const all = await waitFor(() => screen.getByTestId('all-models'), WAIT)
    await waitFor(() => expect(within(all).getAllByTestId('model-row').length).toBe(2), WAIT)
    expect(within(all).queryByRole('button', { name: 'Claude Sonnet' })).toBeNull()
    expect(within(all).queryByRole('checkbox')).toBeNull()
  })

  it('a `model` parameter opens that model’s details', async () => {
    nav.search = 'tab=models&model=anthropic%3Aclaude-haiku'
    renderTab()
    const all = await waitFor(() => screen.getByTestId('all-models'), WAIT)

    const details = await waitFor(() => within(all).getByTestId('model-details'), WAIT)
    expect(details.textContent).toContain('Claude Haiku')
    expect(within(details).queryByRole('button', { name: /choose this model/i })).toBeNull()
  })

  it('a `model` parameter opens nothing for a person who reads the section only', async () => {
    who.role = 'viewer'
    nav.search = 'model=anthropic%3Aclaude-haiku'
    renderTab({ readOnly: true })
    const all = await waitFor(() => screen.getByTestId('all-models'), WAIT)

    await waitFor(() => expect(within(all).getAllByTestId('model-row').length).toBe(2), WAIT)
    // The same address opens the details for a manager within WAIT (above); here they never come.
    await expect(waitFor(() => within(all).getByTestId('model-details'), { timeout: 1000 })).rejects.toThrow()
    expect(within(all).getAllByTestId('model-row').length).toBe(2)
    expect(screen.queryByTestId('linked-model-missing')).toBeNull()
  })

  it('a `model` parameter that names nothing listed says so', async () => {
    nav.search = 'tab=models&model=anthropic%3Aclaude-gone'
    renderTab()

    await waitFor(() => expect(screen.getByTestId('linked-model-missing')).toBeInTheDocument(), WAIT)
    expect(screen.queryByTestId('model-details')).toBeNull()
  })
})

describe('Agents that cannot run (section 2)', () => {
  const STOPPED = {
    agent_id: 7, name: 'Writer', provider: 'openai', provider_label: 'OpenAI', model_id: 'gpt-x', is_auto: false,
    reason: { code: 'not_callable', message: 'No API key for OpenAI gpt-x.' }, fix: null,
  }

  it('is not drawn when no agent is stopped', async () => {
    renderTab()
    await settled()
    expect(screen.queryByTestId('cannot-run')).toBeNull()
    expect(screen.queryByTestId('cannot-run-failed')).toBeNull()
  })

  it('sits between the header and the default model, and its link reaches the provider’s block', async () => {
    setModelsWorld({ cannotRun: { ...NOBODY_STOPPED, agents: [STOPPED], total: 1 } })
    renderTab()
    await settled()
    const section = await screen.findByTestId('cannot-run', {}, WAIT)
    const order = [screen.getByTestId('models-usable'), section, screen.getByTestId('default-model')]
    expect(order[0].compareDocumentPosition(order[1]) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(order[1].compareDocumentPosition(order[2]) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    const href = within(section).getByTestId('cannot-run-provider-link').getAttribute('href') ?? ''
    expect((await block('openai')).id).toBe(href.slice(1))
  })
})
