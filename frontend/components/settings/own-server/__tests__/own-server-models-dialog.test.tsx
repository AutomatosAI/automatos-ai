/**
 * PRD-285 §5.4 (US-106): "Models on your server".
 *
 * The dialog shows the host and what the server lists, marks what is added, adds a model
 * with how much it reads (never without it), changes and removes an added one, and shows
 * every refusal from the backend (409, 422, 502) exactly as the backend sent it.
 *
 * The added models are the catalogue's rows on `own_server` (`GET /api/marketplace/llm/catalog`
 * with `provider=own_server`, PRD-287 US-304), answered here by the apiClient double.
 */
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'
import { model } from '@/components/models/__tests__/model-fixtures'
import type { CatalogModel } from '@/components/models/model-types'

const api = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  patch: vi.fn(),
  delete: vi.fn(),
}))
const toastSuccess = vi.hoisted(() => vi.fn())
const workspace = vi.hoisted(() => ({ current: { workspaceId: 'ws-a', loading: false, error: null } }))

vi.mock('@/lib/api-client', () => ({
  apiClient: {
    get: (path: string) => api.get(path),
    post: (path: string, body: unknown) => api.post(path, body),
    patch: (path: string, body: unknown) => api.patch(path, body),
    delete: (path: string) => api.delete(path),
  },
}))
vi.mock('sonner', () => ({ toast: { success: toastSuccess, error: vi.fn() } }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => workspace.current }))

import { OwnServerModelsDialog } from '../own-server-models-dialog'
import { SIZE_REQUIRED } from '../server-model-values'

const AVAILABLE_PATH = '/api/marketplace/llm/own-server/models/available'
const MODELS_PATH = '/api/marketplace/llm/own-server/models'
const CATALOG_PATH = '/api/marketplace/llm/catalog'

const AVAILABLE = {
  host: '10.0.0.5:8000',
  models: [
    { model_id: 'gemma-4-26b-it', context_window: 32767, added: false },
    { model_id: 'qwen-small', context_window: null, added: false },
    { model_id: 'llama-local', context_window: 65536, added: true },
  ],
}

const ADDED_ROW: CatalogModel = model({
  id: 42,
  model_id: 'llama-local',
  serving_provider: 'own_server',
  serving_provider_label: 'Your own model server',
  model_family: 'own_server',
  context_window: 65536,
  max_output_tokens: 4096,
  input_cost_per_1k: 0,
  output_cost_per_1k: 0,
  supports_functions: true,
  supports_vision: false,
  who_pays: 'own_server',
})
const OTHER_ROUTE_ROW: CatalogModel = { ...ADDED_ROW, id: 7, serving_provider: 'openai', model_id: 'gpt-4o' }
/** The catalogue's answer on `own_server` (a row on another route too, which the dialog leaves out). */
const ADDED_ANSWER = { models: [ADDED_ROW, OTHER_ROUTE_ROW], total: 2, provider_labels: {}, provider_groups: [] }

/** The apiClient double's answer: the server's list, and the catalogue's rows on `own_server`. */
function answerFor(path: string): Promise<unknown> {
  if (path === AVAILABLE_PATH) return Promise.resolve(AVAILABLE)
  if (path.startsWith(`${CATALOG_PATH}?`)) return Promise.resolve(ADDED_ANSWER)
  return Promise.reject(new Error(`unexpected ${path}`))
}

function catalogReads(): URLSearchParams[] {
  return api.get.mock.calls
    .map(([path]) => String(path))
    .filter((path) => path.startsWith(`${CATALOG_PATH}?`))
    .map((path) => new URL(path, 'http://core.test').searchParams)
}

/** A refusal as apiClient throws it: the message is the body's `detail`, the status rides it. */
function refusal(status: number, detail: string) {
  return Object.assign(new Error(detail), { status })
}

/** The dialog as the key row renders it, closed. */
function newClient() {
  return new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  })
}

function renderClosed(client: QueryClient = newClient()) {
  render(
    <QueryClientProvider client={client}>
      <OwnServerModelsDialog />
    </QueryClientProvider>,
  )
}

function renderDialog(client?: QueryClient) {
  renderClosed(client)
  fireEvent.click(screen.getByRole('button', { name: /models/i }))
}

const WORKSPACE_A = { workspaceId: 'ws-a', loading: false, error: null }
const WORKSPACE_B = { workspaceId: 'ws-b', loading: false, error: null }
const AVAILABLE_B = { host: '10.9.9.9:8000', models: [] }

beforeAll(() => {
  // jsdom has no ResizeObserver; the form's Radix switches measure their hidden input with it.
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
})

afterAll(() => {
  vi.unstubAllGlobals()
})

beforeEach(() => {
  workspace.current = WORKSPACE_A
  api.get.mockImplementation(answerFor)
})

afterEach(() => {
  cleanup()
  Object.values(api).forEach((fn) => fn.mockReset())
  toastSuccess.mockReset()
})

describe('OwnServerModelsDialog: closed', () => {
  it('asks nothing of the server or the catalogue until it is opened', async () => {
    renderClosed()
    await act(async () => {})

    expect(screen.getByRole('button', { name: /models/i })).toBeInTheDocument()
    expect(api.get).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: /models/i }))
    await waitFor(() => expect(api.get).toHaveBeenCalledWith(AVAILABLE_PATH))
    await waitFor(() => expect(catalogReads().map((params) => params.get('provider'))).toEqual(['own_server']))
  })
})

describe('OwnServerModelsDialog: what the server lists', () => {
  it('shows the host, marks an added model, and offers Add for the rest', async () => {
    renderDialog()
    const list = await screen.findByTestId('server-models')
    expect(list).toHaveTextContent('From 10.0.0.5:8000')
    expect(within(list).getByText('Added')).toBeInTheDocument()
    expect(within(list).getByRole('button', { name: 'Add gemma-4-26b-it' })).toBeInTheDocument()
    expect(within(list).getByRole('button', { name: 'Add qwen-small' })).toBeInTheDocument()
    expect(within(list).queryByRole('button', { name: 'Add llama-local' })).toBeNull()
    expect(within(list).getByText('Size not reported')).toBeInTheDocument()
  })

  it('lists only the added models served by your own server', async () => {
    renderDialog()
    const added = await screen.findByTestId('added-models')
    expect(added).toHaveTextContent('llama-local')
    expect(added).not.toHaveTextContent('gpt-4o')
  })

  it('shows a 502 from the server list exactly as sent', async () => {
    const detail = 'Your model server at 10.0.0.5:8000 could not be reached: connection refused.'
    api.get.mockRejectedValue(refusal(502, detail))
    renderDialog()
    expect(await screen.findByTestId('server-models-error')).toHaveTextContent(detail)
  })
})

describe('OwnServerModelsDialog: switching workspace', () => {
  it('keeps a separate cached list for each workspace', async () => {
    const client = newClient()
    renderDialog(client)
    expect(await screen.findByTestId('server-models')).toHaveTextContent('From 10.0.0.5:8000')
    cleanup()

    workspace.current = WORKSPACE_B
    api.get.mockImplementation(() => Promise.resolve(AVAILABLE_B))
    renderDialog(client)

    const list = await screen.findByTestId('server-models')
    expect(list).toHaveTextContent('From 10.9.9.9:8000')
    expect(list).not.toHaveTextContent('10.0.0.5:8000')
    expect(client.getQueryData(['own-server-models-available', 'ws-a'])).toEqual(AVAILABLE)
    expect(client.getQueryData(['own-server-models-available', 'ws-b'])).toEqual(AVAILABLE_B)
  })
})

describe('OwnServerModelsDialog: adding a model', () => {
  it('fills in the size the server reported and sends tools on, images off', async () => {
    api.post.mockResolvedValue({ ...ADDED_ROW, id: 43, model_id: 'gemma-4-26b-it' })
    renderDialog()
    fireEvent.click(await screen.findByRole('button', { name: 'Add gemma-4-26b-it' }))

    expect(screen.getByLabelText('How much it reads (tokens)')).toHaveValue('32767')
    fireEvent.click(screen.getByRole('button', { name: 'Add model' }))

    await waitFor(() => expect(api.post).toHaveBeenCalled())
    expect(api.post).toHaveBeenCalledWith(MODELS_PATH, {
      model_id: 'gemma-4-26b-it',
      context_window: 32767,
      supports_functions: true,
      supports_vision: false,
      supports_reasoning: false,
    })
    await waitFor(() => expect(toastSuccess).toHaveBeenCalledWith('gemma-4-26b-it added'))
  })

  it('cannot be sent twice while the first request is out', async () => {
    let answer: (row: CatalogModel) => void = () => undefined
    api.post.mockReturnValue(new Promise<CatalogModel>((resolve) => { answer = resolve }))
    renderDialog()
    fireEvent.click(await screen.findByRole('button', { name: 'Add gemma-4-26b-it' }))
    fireEvent.click(screen.getByRole('button', { name: 'Add model' }))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Add model' })).toBeDisabled())
    fireEvent.click(screen.getByRole('button', { name: 'Add model' }))
    await act(async () => { answer({ ...ADDED_ROW, id: 45, model_id: 'gemma-4-26b-it' }) })
    await waitFor(() => expect(toastSuccess).toHaveBeenCalledWith('gemma-4-26b-it added'))
    expect(api.post).toHaveBeenCalledTimes(1)
  })

  it('refuses a size of 10,000,001 and sends nothing; 10,000,000 is sent', async () => {
    api.post.mockResolvedValue({ ...ADDED_ROW, id: 44, model_id: 'my-tuned-model' })
    renderDialog()
    fireEvent.click(await screen.findByRole('button', { name: 'Add a model by name' }))
    fireEvent.change(screen.getByLabelText('Model name'), { target: { value: 'my-tuned-model' } })
    fireEvent.change(screen.getByLabelText('How much it reads (tokens)'), { target: { value: '10000001' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add model' }))

    expect(screen.getByRole('alert')).toHaveTextContent(SIZE_REQUIRED)
    expect(api.post).not.toHaveBeenCalled()

    fireEvent.change(screen.getByLabelText('How much it reads (tokens)'), { target: { value: '10000000' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add model' }))
    await waitFor(() => expect(api.post).toHaveBeenCalled())
    expect(api.post).toHaveBeenCalledWith(MODELS_PATH, expect.objectContaining({ context_window: 10_000_000 }))
  })

  it('will not send a model typed by name without the size it reads', async () => {
    renderDialog()
    fireEvent.click(await screen.findByRole('button', { name: 'Add a model by name' }))
    fireEvent.change(screen.getByLabelText('Model name'), { target: { value: 'my-tuned-model' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add model' }))

    expect(screen.getByRole('alert')).toHaveTextContent(SIZE_REQUIRED)
    expect(api.post).not.toHaveBeenCalled()
  })

  it.each([
    { status: 409, detail: 'The model name qwen-small is already held on this install.' },
    { status: 422, detail: 'qwen-small reads 4096 tokens; a model needs at least 16000 to run an agent.' },
  ])('shows a $status refusal exactly as sent and keeps the form open', async ({ status, detail }) => {
    api.post.mockRejectedValue(refusal(status, detail))
    renderDialog()
    fireEvent.click(await screen.findByRole('button', { name: 'Add qwen-small' }))
    fireEvent.change(screen.getByLabelText('How much it reads (tokens)'), { target: { value: '4096' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add model' }))

    expect(await screen.findByTestId('own-server-refusal')).toHaveTextContent(detail)
    expect(screen.getByTestId('own-server-refusal').textContent).toBe(detail)
    expect(screen.getByTestId('server-model-form')).toBeInTheDocument()
    expect(toastSuccess).not.toHaveBeenCalled()
  })
})

describe('OwnServerModelsDialog: cancelling after a refusal', () => {
  it('no longer shows the refusal once the form is cancelled', async () => {
    const detail = 'The model name qwen-small is already held on this install.'
    api.post.mockRejectedValue(refusal(409, detail))
    renderDialog()
    fireEvent.click(await screen.findByRole('button', { name: 'Add qwen-small' }))
    fireEvent.change(screen.getByLabelText('How much it reads (tokens)'), { target: { value: '4096' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add model' }))
    expect(await screen.findByTestId('own-server-refusal')).toHaveTextContent(detail)

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))

    expect(screen.queryByTestId('own-server-refusal')).toBeNull()
    expect(screen.getByTestId('server-models')).toBeInTheDocument()
  })
})

describe('OwnServerModelsDialog: an added model', () => {
  it('changes it through PATCH with its row id, leaving out a most-it-may-write left as it was', async () => {
    api.patch.mockResolvedValue({ ...ADDED_ROW, supports_functions: false })
    renderDialog()
    fireEvent.click(await screen.findByTitle('Edit llama-local'))

    expect(screen.getByLabelText('How much it reads (tokens)')).toHaveValue('65536')
    fireEvent.click(screen.getByRole('switch', { name: 'Can use tools' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(api.patch).toHaveBeenCalled())
    expect(api.patch).toHaveBeenCalledWith(`${MODELS_PATH}/42`, {
      context_window: 65536,
      supports_functions: false,
      supports_vision: false,
      supports_reasoning: false,
    })
  })

  it('sends max_output_tokens: null when the field is cleared, so the default applies again', async () => {
    api.patch.mockResolvedValue(ADDED_ROW)
    renderDialog()
    fireEvent.click(await screen.findByTitle('Edit llama-local'))

    const output = screen.getByLabelText('Most it may write (tokens)')
    expect(output).toHaveValue('4096')
    fireEvent.change(output, { target: { value: '' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(api.patch).toHaveBeenCalled())
    expect(api.patch).toHaveBeenCalledWith(`${MODELS_PATH}/42`, {
      context_window: 65536,
      max_output_tokens: null,
      supports_functions: true,
      supports_vision: false,
      supports_reasoning: false,
    })
  })

  it('marks it as one that thinks through PATCH', async () => {
    api.patch.mockResolvedValue({ ...ADDED_ROW, supports_reasoning: true })
    renderDialog()
    fireEvent.click(await screen.findByTitle('Edit llama-local'))
    fireEvent.click(screen.getByRole('switch', { name: 'Thinks before it answers' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(api.patch).toHaveBeenCalled())
    expect(api.patch).toHaveBeenCalledWith(`${MODELS_PATH}/42`, expect.objectContaining({ supports_reasoning: true }))
  })

  /** Presses Remove on the added model, and hands back the question (PRD-315 8.5). */
  async function askToRemove(): Promise<HTMLElement> {
    renderDialog()
    fireEvent.click(await screen.findByTitle('Remove llama-local'))
    return screen.getByRole('alertdialog', { name: 'Remove llama-local?' })
  }

  it('asks before it is removed, and Cancel removes nothing', async () => {
    const question = await askToRemove()
    expect(question).toHaveTextContent('The model stays on your server')
    fireEvent.click(within(question).getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByRole('alertdialog')).toBeNull()
    expect(api.delete).not.toHaveBeenCalled()
  })

  it('removes it through DELETE once Remove is pressed', async () => {
    api.delete.mockResolvedValue(undefined)
    fireEvent.click(within(await askToRemove()).getByRole('button', { name: 'Remove' }))
    await waitFor(() => expect(toastSuccess).toHaveBeenCalledWith('llama-local removed'))
    expect(api.delete).toHaveBeenCalledWith(`${MODELS_PATH}/42`)
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
  })

  it('stays open on a 409, and shows the agents it names exactly as sent', async () => {
    const detail = 'llama-local is used by these agents: Research Bot, Support Desk.'
    api.delete.mockRejectedValue(refusal(409, detail))
    const question = await askToRemove()
    fireEvent.click(within(question).getByRole('button', { name: 'Remove' }))

    await waitFor(() => expect(api.delete).toHaveBeenCalledWith(`${MODELS_PATH}/42`))
    expect((await within(question).findByTestId('own-server-refusal')).textContent).toBe(detail)
    expect(screen.getByRole('alertdialog')).toBeInTheDocument()
  })
})
