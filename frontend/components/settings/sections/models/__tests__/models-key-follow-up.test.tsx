/**
 * PRD-287 US-402, US-403, R16 on Settings → Models — what a key that passed did, said in the same dialog after
 * Replace and after Test: the model Auto moved to and the agents that still cannot run, kept open until Done. A
 * Test with nothing to show opens no dialog; the key check row says the provider's words. The apiClient double
 * answers the key routes in their wire shapes (`ApiKeyOut`, `ApiKeyTestResult` with `auto_move` and
 * `agents_to_move`).
 */
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn(), request: vi.fn() }))
const policyApi = vi.hoisted(() => ({ fetchModelPolicyResult: vi.fn() }))
const registry = vi.hoisted(() => ({ current: null as unknown }))

vi.mock('@/lib/theme-host/api', async (actual) => ({ ...(await actual<object>()), useStepUp: <T,>(action: T): T => action }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/api/model-policy', async (actual) => ({ ...(await actual<object>()), ...policyApi }))
vi.mock('@/hooks/use-provider-registry', async (actual) => ({
  ...(await actual<object>()), useProviderRegistry: () => registry.current,
}))
vi.mock('@/lib/llm-defaults', async (actual) => ({
  ...(await actual<object>()), fetchPlatformDefaultRoute: () => Promise.resolve({ provider: 'openai', model_id: 'model-a' }),
}))
vi.mock('@/components/settings/models/agents/use-move-agents', async (actual) => ({
  ...(await actual<object>()), refreshAgentReads: () => undefined,
}))
vi.mock('@/components/models/model-field', () => ({ ModelField: () => null }))
vi.mock('@/components/settings/models/use-models-summary', () => ({
  useModelsSummary: () => ({ answer: null, loading: false, failed: false, retry: () => undefined }),
}))
vi.mock('@/components/settings/models/all-models-section', () => ({ AllModelsSection: () => null }))
vi.mock('@/components/settings/models/agents/cannot-run-section', () => ({ CannotRunSection: () => null }))
vi.mock('@/components/settings/models/azure/azure-deployments', () => ({ AzureDeployments: () => null }))
vi.mock('@/components/settings/own-server/own-server-models-dialog', () => ({ OwnServerModelsDialog: () => null }))
vi.mock('@/components/settings/WhereCallsGoCard', () => ({ WhereCallsGoCard: () => null }))
vi.mock('@/components/settings/models/limit/use-model-limit', () => ({
  useModelLimit: () => ({
    loading: false, failed: false, read: { limited: false, can_change: true, models: [] },
    retry: () => undefined, refresh: () => undefined,
  }),
}))
vi.mock('@/components/settings/models/limit/use-limit-change', () => ({
  useLimitChange: () => ({
    busy: false, error: null, pending: null, askSwitch: () => undefined, askRemove: () => undefined,
    confirm: () => undefined, cancel: () => undefined,
  }),
}))
vi.mock('@/components/settings/models/limit/limit-change-dialog', () => ({ LimitChangeDialog: () => null }))
vi.mock('@/components/settings/models/limit/limit-list', () => ({ LimitList: () => null }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { id: 'w1' } }) }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/models',
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn() } }))

import { DONE, autoNowRunsOn } from '@/components/settings/models/agents/agent-move-copy'
import type { AgentsToMove, AutoMove } from '@/components/settings/models/agents/agent-move-types'
import { TEST_KEY } from '../copy'
import { REGISTRY, openModels, policy, routeReads, savedKey } from './models-world'

const MOVED_AUTO: AutoMove = { moved: true, code: 'moved', provider: 'anthropic', model_id: 'claude-s', reason: null }

function stopped(agentId: number, name: string) {
  return {
    agent_id: agentId, name, provider: 'openai', provider_label: 'OpenAI', model_id: 'gpt-x', is_auto: false,
    reason: { code: 'not_callable', message: 'No API key for OpenAI gpt-x.' },
  }
}

const TWO_STOPPED: AgentsToMove = { agents: [stopped(7, 'Writer'), stopped(8, 'Reader')], total: 2, more: 0, listed_max: 50, error: null }
const NONE_STOPPED: AgentsToMove = { agents: [], total: 0, more: 0, listed_max: 50, error: null }
const PASSED = { valid: true, message: 'API key is valid', tested_at: '2026-12-05T09:30:00+00:00' }

function setWorld() {
  routeReads(api.get, { keys: [savedKey(1, 'anthropic')] })
  policyApi.fetchModelPolicyResult.mockResolvedValue({ policy: policy(), ok: true })
}

async function anthropicCard() {
  const blocks = await screen.findAllByTestId('provider-block')
  return within(blocks.find((element) => element.dataset.provider === 'anthropic') as HTMLElement)
}

beforeEach(() => {
  window.localStorage.clear()
  Object.values(api).forEach((fn) => fn.mockReset())
  policyApi.fetchModelPolicyResult.mockReset()
  registry.current = REGISTRY
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Models, what a key that passed did', () => {
  it('Replace keeps the dialog open on the result until Done', async () => {
    setWorld()
    api.post.mockResolvedValue({
      ...savedKey(12, 'anthropic'), validation: PASSED, auto_move: MOVED_AUTO, agents_to_move: TWO_STOPPED,
    })
    api.delete.mockResolvedValue({})
    await openModels(false)
    const card = await anthropicCard()
    fireEvent.click(card.getByRole('button', { name: 'Replace' }))
    fireEvent.change(card.getByLabelText('New value for API key'), { target: { value: 'typed-anthropic-value' } })
    await act(async () => { fireEvent.click(card.getByRole('button', { name: 'Save key' })) })
    const dialog = within(await screen.findByTestId('key-follow-up-dialog'))
    expect(dialog.getByTestId('auto-move-line')).toHaveTextContent(autoNowRunsOn('claude-s', 'Anthropic'))
    expect(dialog.getAllByTestId('agent-to-move')).toHaveLength(2)
    expect(api.delete).toHaveBeenCalledWith('/api/keys/1')
    fireEvent.click(dialog.getByRole('button', { name: DONE }))
    await waitFor(() => expect(screen.queryByTestId('key-follow-up-dialog')).toBeNull())
  })

  it('a Test that passed shows what it changed in the same dialog', async () => {
    setWorld()
    api.post.mockResolvedValue({
      valid: true, message: 'API key is valid', provider: 'anthropic', auto_move: MOVED_AUTO, agents_to_move: NONE_STOPPED,
    })
    await openModels(false)
    const check = within((await anthropicCard()).getByTestId('key-check'))
    await act(async () => { fireEvent.click(check.getByRole('button', { name: TEST_KEY })) })
    const dialog = within(await screen.findByTestId('key-follow-up-dialog'))
    expect(api.post).toHaveBeenCalledWith('/api/keys/1/test')
    expect(dialog.getByTestId('auto-move-line')).toHaveTextContent(autoNowRunsOn('claude-s', 'Anthropic'))
  })

  it('a Test that passed with nothing to show opens no dialog, and the row says the provider’s words', async () => {
    setWorld()
    api.post.mockResolvedValue({
      valid: true, message: 'API key is valid', provider: 'anthropic', auto_move: null, agents_to_move: NONE_STOPPED,
    })
    await openModels(false)
    const check = within((await anthropicCard()).getByTestId('key-check'))
    await act(async () => { fireEvent.click(check.getByRole('button', { name: TEST_KEY })) })
    expect(await check.findByRole('status')).toHaveTextContent('API key is valid')
    expect(screen.queryByTestId('key-follow-up-dialog')).toBeNull()
  })
})
