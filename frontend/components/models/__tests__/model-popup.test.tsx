/**
 * PRD-287 US-302 — the model popup, rendered for real over an apiClient double that answers the
 * catalogue and the provider registry in their wire shapes (catalog-world.ts).
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))
const ws = vi.hoisted(() => ({ role: 'owner', loading: false }))

vi.mock('@/lib/theme-host/api', async (actual) => ({ ...(await actual<object>()), useStepUp: <T,>(action: T): T => action }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: ws.loading ? null : { id: 'ws-1', role: ws.role }, isLoading: ws.loading }),
}))

import { resetProviderRegistryCache } from '@/hooks/use-provider-registry'
import {
  ASK_FOR_A_KEY, CHANGE_THE_LIST, INSTALL_LOCKED, NO_WORKING_KEY, SEARCH_MODELS, SHOW_NO_TOOLS, WORKSPACE_LIMITED,
} from '../model-copy'
import { ModelPopup } from '../model-popup'
import type { ModelPurpose } from '../model-types'
import {
  BULK_TOTAL, HAIKU, NO_TOOLS, QUARANTINED, SAVED_KEY, catalogRequests, keySaved, routeAnswer, setWorld,
} from './catalog-world'

const WAIT = { timeout: 3000 }

function renderPopup(onPick = vi.fn(), purpose: ModelPurpose = 'agent', problem: string | null = null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  render(
    <ModelPopup open onOpenChange={vi.fn()} purpose={purpose} current={{ model_id: 'claude-sonnet', provider: 'anthropic' }}
      problem={problem} onPick={onPick} />,
    { wrapper },
  )
  return onPick
}

function groupsInOrder(): string[] {
  return screen.getAllByTestId('model-group').map((element) => element.getAttribute('data-provider') ?? '')
}

function group(provider: string): HTMLElement {
  const found = screen.getAllByTestId('model-group').find((element) => element.getAttribute('data-provider') === provider)
  if (!found) throw new Error(`no group ${provider}`)
  return found
}

async function row(modelId: string): Promise<HTMLElement> {
  return waitFor(() => {
    const found = screen.queryAllByTestId('model-row').find((element) => element.getAttribute('data-model') === modelId)
    if (!found) throw new Error(`no row for ${modelId}`)
    return found
  }, WAIT)
}

/** Opens a closed provider's group: what it says and offers is drawn only then (PRD-315 1.3). */
function openGroup(provider: string): HTMLElement {
  const closed = group(provider)
  fireEvent.click(within(closed).getByRole('button', { expanded: false }))
  return closed
}

function hasRow(modelId: string): boolean {
  return screen.queryAllByTestId('model-row').some((element) => element.getAttribute('data-model') === modelId)
}

beforeEach(() => {
  ws.role = 'owner'
  ws.loading = false
  setWorld({})
  resetProviderRegistryCache()
  api.get.mockReset()
  api.post.mockReset()
  api.get.mockImplementation(routeAnswer)
})

afterEach(cleanup)

describe('the groups', () => {
  it('draws callable providers first and the closed one last, saying what a key would add once it is opened', async () => {
    renderPopup()
    await row('claude-sonnet')
    expect(groupsInOrder()).toEqual(['anthropic', 'openai'])
    const closed = group('openai')
    expect(closed).toHaveAttribute('data-callable', 'false')
    expect(within(closed).getByRole('button', { expanded: false })).toHaveTextContent(NO_WORKING_KEY)
    expect(within(closed).queryByTestId('closed-group-info')).toBeNull()
    expect(hasRow('gpt-x')).toBe(false)

    openGroup('openai')
    // Each of its models gives the reason too, so what the group says is read in the group's own box.
    const said = within(within(closed).getByTestId('closed-group-info'))
    expect(said.getByText('A key would add 40 models.')).toBeInTheDocument()
    expect(said.getByText('No key for this provider. Add one in Settings.')).toBeInTheDocument()
    expect(hasRow('gpt-x')).toBe(true)
  })

  it('marks the suggested model of a provider, and only that one', async () => {
    renderPopup()
    expect(within(await row('claude-sonnet')).getByTestId('suggested-mark')).toHaveTextContent('Suggested')
    expect(within(await row('claude-haiku')).queryByTestId('suggested-mark')).toBeNull()
  })

  it('draws no closed group and says so in the footer under the install lock', async () => {
    setWorld({ locked: true })
    renderPopup()
    await row('claude-haiku')
    expect(groupsInOrder()).toEqual(['anthropic'])
    expect(screen.getByTestId('install-locked')).toHaveTextContent(INSTALL_LOCKED)
    expect(screen.queryByRole('button', { name: /add a key/i })).toBeNull()
  })
})

describe('Add a key', () => {
  it('is a button for an owner or admin', async () => {
    renderPopup()
    await row('claude-sonnet')
    openGroup('openai')
    expect(await screen.findByRole('button', { name: 'Add a key for OpenAI' }, WAIT)).toBeInTheDocument()
    expect(screen.queryByText(ASK_FOR_A_KEY)).toBeNull()
  })

  it('is the ask line for anyone else, with no button', async () => {
    ws.role = 'editor'
    renderPopup()
    await row('claude-sonnet')
    openGroup('openai')
    await waitFor(() => expect(screen.getByText(ASK_FOR_A_KEY)).toBeInTheDocument(), WAIT)
    expect(screen.queryByRole('button', { name: /add a key/i })).toBeNull()
  })

  it('shows neither while the role is not known, nor where the install keeps keys to itself', async () => {
    ws.loading = true
    renderPopup()
    await row('claude-sonnet')
    openGroup('openai')
    expect(screen.getByTestId('key-control-pending')).toBeInTheDocument()
    expect(screen.queryByText(ASK_FOR_A_KEY)).toBeNull()
    expect(screen.queryByRole('button', { name: /add a key/i })).toBeNull()
    cleanup()

    ws.loading = false
    setWorld({ workspaceKeys: false })
    resetProviderRegistryCache()
    renderPopup()
    await row('claude-sonnet')
    openGroup('openai')
    await waitFor(() => expect(screen.queryByTestId('key-control-pending')).toBeNull(), WAIT)
    expect(screen.queryByText(ASK_FOR_A_KEY)).toBeNull()
    expect(screen.queryByRole('button', { name: /add a key/i })).toBeNull()
  })

  it('opens the key form in the popup; a save that works opens the group and the person carries on', async () => {
    api.post.mockImplementation(async () => {
      keySaved()
      return SAVED_KEY
    })
    const onPick = renderPopup()
    await row('claude-sonnet')
    openGroup('openai')
    fireEvent.click(await screen.findByRole('button', { name: 'Add a key for OpenAI' }, WAIT))

    expect(screen.getByTestId('popup-key-form')).toHaveTextContent('Add a key for OpenAI')
    fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'sk-openai-key' } })
    fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))

    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/keys', expect.objectContaining({
      provider: 'openai', api_key: 'sk-openai-key',
    })), WAIT)
    await waitFor(() => expect(group('openai')).toHaveAttribute('data-callable', 'true'), WAIT)
    const gpt = await row('gpt-x')
    expect(gpt).toHaveAttribute('data-choosable', 'true')
    fireEvent.click(within(gpt).getByRole('button', { name: 'GPT X' }))
    expect(onPick).toHaveBeenCalledWith(expect.objectContaining({ model_id: 'gpt-x', serving_provider: 'openai' }))
  })
})

describe('the rows', () => {
  it('shows why a model cannot be chosen, and does not pick it', async () => {
    const onPick = renderPopup()
    const old = await row(QUARANTINED.model_id)
    expect(within(old).getByTestId('model-reason')).toHaveTextContent('This model is quarantined in this workspace.')
    const button = within(old).getByRole('button', { name: 'Claude Old' })
    expect(button).toHaveAttribute('aria-disabled', 'true')
    fireEvent.click(button)
    expect(onPick).not.toHaveBeenCalled()
  })

  it('"Show models without tool calling" asks the server for them; a note does not bar the pick', async () => {
    const onPick = renderPopup()
    await row('claude-sonnet')
    expect(hasRow(NO_TOOLS.model_id)).toBe(false)
    expect(catalogRequests(api.get.mock.calls).every((params) => !params.has('include_no_tools'))).toBe(true)

    fireEvent.click(screen.getByRole('switch', { name: SHOW_NO_TOOLS }))
    const plain = await row(NO_TOOLS.model_id)
    expect(catalogRequests(api.get.mock.calls).some((params) => params.get('include_no_tools') === 'true')).toBe(true)
    expect(within(plain).getByTestId('model-note')).toHaveTextContent('does not do tool calling')
    fireEvent.click(within(plain).getByRole('button', { name: 'Claude Plain' }))
    expect(onPick).toHaveBeenCalledWith(expect.objectContaining({ model_id: 'claude-plain' }))
  })

  it('offers no "Show models without tool calling" when the list is only read', async () => {
    renderPopup(vi.fn(), 'list')
    await row('claude-sonnet')
    expect(screen.queryByRole('switch', { name: SHOW_NO_TOOLS })).toBeNull()
  })

  it('opens a model’s details inside the popup, facts only', async () => {
    const onPick = renderPopup()
    fireEvent.click(within(await row('claude-haiku')).getByRole('button', { name: 'Details: Claude Haiku' }))
    const details = screen.getByTestId('model-details')
    for (const term of ['Made by', 'Served by', 'Who pays', 'Accepts', 'Can do', 'Size', 'Price']) {
      expect(within(details).getByText(term)).toBeInTheDocument()
    }
    expect(within(details).queryByText(/recommended/i)).toBeNull()
    fireEvent.click(within(details).getByRole('button', { name: 'Choose this model' }))
    expect(onPick).toHaveBeenCalledWith(expect.objectContaining({ model_id: HAIKU.model_id }))
  })

  it('walks the rows with the arrow keys', async () => {
    renderPopup()
    const first = within(await row('claude-sonnet')).getByRole('button', { name: 'Claude Sonnet' })
    first.focus()
    fireEvent.keyDown(first, { key: 'ArrowDown' })
    expect(document.activeElement).toBe(within(await row('claude-haiku')).getByRole('button', { name: 'Claude Haiku' }))
  })

  it('draws the band when the model in use cannot run', async () => {
    renderPopup(vi.fn(), 'agent', 'No key for this provider. Add one in Settings.')
    expect(screen.getByTestId('model-popup-band')).toHaveTextContent('No key for this provider.')
  })
})

describe('search and paging run on the server', () => {
  it('sends the typed term once the typing stops, and lists what the server found', async () => {
    renderPopup()
    await row('claude-sonnet')
    fireEvent.change(screen.getByLabelText(SEARCH_MODELS), { target: { value: 'hai' } })
    expect(catalogRequests(api.get.mock.calls).some((params) => params.get('search') === 'hai')).toBe(false)

    await waitFor(() => expect(catalogRequests(api.get.mock.calls).some((params) => params.get('search') === 'hai')).toBe(true), WAIT)
    await row('claude-haiku')
    await waitFor(() => expect(hasRow('claude-sonnet')).toBe(false), WAIT)
  })

  it('loads sixty, then asks for the next sixty on request', async () => {
    setWorld({ bulk: true })
    renderPopup()
    await row('bulk-0')
    expect(screen.getByTestId('model-count')).toHaveTextContent(`Showing 60 of ${BULK_TOTAL} models`)
    expect(catalogRequests(api.get.mock.calls)[0].get('limit')).toBe('60')

    fireEvent.click(screen.getByText('Show 60 more'))
    await row('bulk-60')
    expect(catalogRequests(api.get.mock.calls).some((params) => params.get('offset') === '60' && params.get('limit') === '60')).toBe(true)
  })
})

describe('the owner limit in the footer (US-401)', () => {
  it('says the workspace is limited, with a link to the list for an owner or admin', async () => {
    setWorld({ limited: true })
    renderPopup()
    await row('claude-sonnet')
    expect(screen.getByTestId('workspace-limited')).toHaveTextContent(WORKSPACE_LIMITED)
    const link = screen.getByRole('link', { name: CHANGE_THE_LIST })
    expect(link).toHaveAttribute('href', '/settings/models#model-limit')
  })

  it('gives anyone else the line without the link', async () => {
    ws.role = 'editor'
    setWorld({ limited: true })
    renderPopup()
    await row('claude-sonnet')
    expect(screen.getByTestId('workspace-limited')).toHaveTextContent(WORKSPACE_LIMITED)
    expect(screen.queryByRole('link', { name: CHANGE_THE_LIST })).toBeNull()
  })

  it('says nothing for a workspace that is not limited, and filters nothing on the client', async () => {
    renderPopup()
    await row('claude-sonnet')
    expect(screen.queryByTestId('workspace-limited')).toBeNull()
    expect(hasRow('claude-haiku')).toBe(true)
  })
})
