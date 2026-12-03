/**
 * PRD-287 US-402, US-403, R16 — what a key that passed did, shown the same wherever a key is saved or tested:
 * the key form (Settings' Add key and the model popup's "Add a key" draw the same `ApiKeyForm`), Replace, and
 * Test. The apiClient double answers the key routes in their wire shapes (`ApiKeyOut`, `ApiKeyTestResult`
 * with `auto_move` and `agents_to_move`, `orchestrator/api/model_moves_out.py`) and the move route
 * (`MoveOut`); the tab's reads come from models-world.ts.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { toast } from 'sonner'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', role: 'owner' }, isLoading: false }),
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', role: 'owner' }, isLoading: false }),
}))
vi.mock('../../WhereCallsGoCard', () => ({ WhereCallsGoCard: () => null }))

import { resetModelPolicyCache } from '@/hooks/use-model-policy'
import { resetProviderRegistryCache } from '@/hooks/use-provider-registry'
import { ApiKeysSettingsTab } from '../../ApiKeysSettingsTab'
import { ApiKeyForm } from '../../api-key-form'
import { DONE, MOVED_TITLE, MOVE_THEM_TOO, NOT_MOVED_TITLE, autoNowRunsOn, moreAgents } from '../agents/agent-move-copy'
import type { AgentsToMove, AutoMove, KeyFollowUpFields, MoveAnswer } from '../agents/agent-move-types'
import { REPLACE_SUBMIT } from '../models-copy'
import { ReplaceKeyDialog } from '../replace-key-dialog'
import { modelsRouteAnswer, setModelsWorld } from './models-world'

const WAIT = { timeout: 3000 }
const MOVE_PATH = '/api/models/agents/move'
const STILL_NEEDS = 'Auto still needs a model: claude-s on Anthropic does not do tool calling.'

const MOVED_AUTO: AutoMove = { moved: true, code: 'moved', provider: 'anthropic', model_id: 'claude-s', reason: null }
const REFUSED_AUTO: AutoMove = { moved: false, code: 'refused', provider: 'anthropic', model_id: 'claude-s', reason: STILL_NEEDS }
const CAN_RUN_AUTO: AutoMove = { moved: false, code: 'auto_can_run', provider: 'anthropic', model_id: 'claude-s', reason: null }

function stopped(agentId: number, name: string) {
  return {
    agent_id: agentId, name, provider: 'openai', provider_label: 'OpenAI', model_id: 'gpt-x', is_auto: false,
    reason: { code: 'not_callable', message: 'No API key for OpenAI gpt-x.' },
  }
}

const TWO_STOPPED: AgentsToMove = { agents: [stopped(7, 'Writer'), stopped(8, 'Reader')], total: 5, more: 3, listed_max: 50, error: null }
const NONE_STOPPED: AgentsToMove = { agents: [], total: 0, more: 0, listed_max: 50, error: null }

const MOVE_ANSWER: MoveAnswer = {
  moved: [{ agent_id: 7, name: 'Writer', provider: 'anthropic', provider_label: 'Anthropic', model_id: 'claude-s' }],
  not_moved: [{ agent_id: 8, name: 'Reader', reason: 'This workspace is limited to chosen models.' }],
}

function savedKey(followUp: KeyFollowUpFields, id = 9) {
  return {
    id, provider: 'anthropic', display_name: null, masked_key: 'sk-...0009', is_active: true, last_used_at: null,
    usage_count: 0, created_at: '2026-12-03T00:00:00Z',
    validation: { valid: true, message: 'API key is valid', tested_at: '2026-12-03T00:00:00Z' }, ...followUp,
  }
}

let client: QueryClient

function wrapper({ children }: { children: ReactNode }) {
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>
}

function renderForm(answer: KeyFollowUpFields) {
  api.post.mockImplementation((path: string) => (path === MOVE_PATH ? Promise.resolve(MOVE_ANSWER) : Promise.resolve(savedKey(answer))))
  const onSaved = vi.fn()
  render(<ApiKeyForm fixedProvider="anthropic" onSaved={onSaved} onCancel={vi.fn()} />, { wrapper })
  fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'sk-ant-good' } })
  fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))
  return onSaved
}

function movePosts() {
  return api.post.mock.calls.filter(([path]) => path === MOVE_PATH)
}

beforeEach(() => {
  client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  setModelsWorld({})
  resetProviderRegistryCache()
  resetModelPolicyCache()
  Object.values(api).forEach((fn) => fn.mockReset())
  vi.mocked(toast.success).mockClear()
  api.get.mockImplementation(modelsRouteAnswer)
  api.delete.mockResolvedValue({})
})

afterEach(cleanup)

describe('a key saved in the key form', () => {
  it('says Auto now runs on the new model, and closes only on Done', async () => {
    const onSaved = renderForm({ auto_move: MOVED_AUTO, agents_to_move: NONE_STOPPED })
    const line = await screen.findByTestId('auto-move-line', {}, WAIT)
    expect(line).toHaveTextContent(autoNowRunsOn('claude-s', 'Anthropic'))
    expect(line).toHaveAttribute('data-tone', 'done')
    expect(onSaved).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: DONE }))
    expect(onSaved).toHaveBeenCalledTimes(1)
  })

  it('says why Auto still needs a model when it could not be moved', async () => {
    renderForm({ auto_move: REFUSED_AUTO, agents_to_move: NONE_STOPPED })
    const line = await screen.findByTestId('auto-move-line', {}, WAIT)
    expect(line).toHaveTextContent(STILL_NEEDS)
    expect(line).toHaveAttribute('data-tone', 'problem')
  })

  it('says nothing and closes at once when Auto can run and no agent is stopped', async () => {
    const onSaved = renderForm({ auto_move: CAN_RUN_AUTO, agents_to_move: NONE_STOPPED })
    await waitFor(() => expect(onSaved).toHaveBeenCalledTimes(1), WAIT)
    expect(screen.queryByTestId('key-follow-up')).toBeNull()
  })
})

describe('"Move them too"', () => {
  it('lists the agents, moves nothing before the press, then posts their ids to the default and shows who moved', async () => {
    renderForm({ auto_move: CAN_RUN_AUTO, agents_to_move: TWO_STOPPED })
    const offer = await screen.findByTestId('agents-to-move', {}, WAIT)
    const rows = within(offer).getAllByTestId('agent-to-move')
    expect(rows.map((row) => row.textContent)).toEqual(['Writer: gpt-x on OpenAI', 'Reader: gpt-x on OpenAI'])
    expect(screen.getByTestId('agents-to-move-more')).toHaveTextContent(moreAgents(3))
    expect(movePosts()).toHaveLength(0)

    fireEvent.click(within(offer).getByRole('button', { name: MOVE_THEM_TOO }))
    await waitFor(() => expect(movePosts()).toEqual([[MOVE_PATH, { agent_ids: [7, 8], to: 'default' }]]), WAIT)
    const outcome = await screen.findByTestId('move-outcome', {}, WAIT)
    expect(within(outcome).getByText(MOVED_TITLE)).toBeInTheDocument()
    expect(within(outcome).getByTestId('moved-agents')).toHaveTextContent('Writer: now on claude-s on Anthropic')
    expect(within(outcome).getByText(NOT_MOVED_TITLE)).toBeInTheDocument()
    expect(within(outcome).getByTestId('not-moved-agents')).toHaveTextContent('Reader: This workspace is limited to chosen models.')
    expect(within(offer).queryByRole('button', { name: MOVE_THEM_TOO })).toBeNull()
  })

  it('shows the answer’s sentence when the agents could not be listed', async () => {
    renderForm({ auto_move: CAN_RUN_AUTO, agents_to_move: { ...NONE_STOPPED, error: 'The agents could not be listed just now.' } })
    expect(await screen.findByTestId('agents-to-move-error', {}, WAIT)).toHaveTextContent('The agents could not be listed just now.')
  })
})

describe('Replace and Test show the same result', () => {
  it('Replace keeps the dialog open on the result until Done', async () => {
    api.post.mockResolvedValue(savedKey({ auto_move: MOVED_AUTO, agents_to_move: TWO_STOPPED }, 12))
    const onClose = vi.fn()
    const old = { ...savedKey({}, 1), validation: null }
    render(<ReplaceKeyDialog target={{ provider: { value: 'anthropic', label: 'Anthropic' }, keys: [old] }} onClose={onClose} />, { wrapper })
    fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'sk-ant-new' } })
    fireEvent.click(screen.getByRole('button', { name: REPLACE_SUBMIT }))

    expect(await screen.findByTestId('auto-move-line', {}, WAIT)).toHaveTextContent(autoNowRunsOn('claude-s', 'Anthropic'))
    expect(screen.getAllByTestId('agent-to-move')).toHaveLength(2)
    expect(api.delete).toHaveBeenCalledWith('/api/keys/1')
    expect(onClose).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: DONE }))
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it('a Test that passed shows what it changed in a dialog', async () => {
    api.post.mockResolvedValue({ valid: true, message: 'API key is valid', provider: 'anthropic', auto_move: MOVED_AUTO, agents_to_move: NONE_STOPPED })
    render(<ApiKeysSettingsTab />, { wrapper })
    const anthropic = await waitFor(() => {
      const found = screen.queryAllByTestId('provider-block').find((element) => element.getAttribute('data-provider') === 'anthropic')
      if (!found) throw new Error('no block for anthropic')
      return found
    }, WAIT)
    fireEvent.click(within(anthropic).getByTitle('Test key'))

    const dialog = await screen.findByTestId('key-follow-up-dialog', {}, WAIT)
    expect(api.post).toHaveBeenCalledWith('/api/keys/1/test')
    expect(within(dialog).getByTestId('auto-move-line')).toHaveTextContent(autoNowRunsOn('claude-s', 'Anthropic'))
    expect(toast.success).not.toHaveBeenCalled() // the dialog says the result; the toast does not say it again
  })

  it('a Test that passed with nothing to show says so once, in a toast, and opens no dialog', async () => {
    api.post.mockResolvedValue({ valid: true, message: 'API key is valid', provider: 'anthropic', auto_move: null, agents_to_move: NONE_STOPPED })
    render(<ApiKeysSettingsTab />, { wrapper })
    const anthropic = await waitFor(() => {
      const found = screen.queryAllByTestId('provider-block').find((element) => element.getAttribute('data-provider') === 'anthropic')
      if (!found) throw new Error('no block for anthropic')
      return found
    }, WAIT)
    fireEvent.click(within(anthropic).getByTitle('Test key'))

    await waitFor(() => expect(toast.success).toHaveBeenCalledWith('Key is valid'), WAIT)
    expect(screen.queryByTestId('key-follow-up-dialog')).toBeNull()
  })
})
