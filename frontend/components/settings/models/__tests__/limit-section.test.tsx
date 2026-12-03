/**
 * PRD-287 US-401 (§4.5 item 5, D2, D21) — Settings → Models, section 5: "Limit this workspace to chosen
 * models", rendered for real over an apiClient double that answers the limit's routes in their wire shapes
 * (`orchestrator/api/model_limit.py`: LimitOut, ChangeOut).
 *
 * - An editor reads the state and the list: no switch, no buttons.
 * - Switching on shows the preview's agents before anything is confirmed, then confirms with the move chosen;
 *   with no agent affected the dialog still says how the list starts.
 * - Taking a model off previews, then confirms. Switching off is one plain confirm.
 * - A route's refusal is shown in its own sentence. "Add models" sends the ticked models to the add route.
 *
 * The several-at-once form is a stand-in here (it has its own tests in components/models): it ticks one model.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn() }))
const who = vi.hoisted(() => ({ role: 'owner' }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', role: who.role }, isLoading: false }),
}))
vi.mock('@/components/models/model-multi-picker', () => ({
  ModelMultiPicker: ({ label, onChange, hide, tickableReason }: {
    label: string
    onChange: (routes: { model_id: string; provider: string }[]) => void
    hide: readonly { model_id: string }[]
    tickableReason: string | null
  }) => (
    <button type="button" data-testid="multi-picker" data-hidden={hide.map((route) => route.model_id).join(',')}
      data-tickable={tickableReason ?? ''} onClick={() => onChange([{ model_id: 'gpt-out', provider: 'openrouter' }])}>
      {label}
    </button>
  ),
}))

import { answer, group } from '@/components/models/__tests__/model-fixtures'
import {
  ADD_MODELS, LIMIT_OFF, LIMIT_ON, LIMIT_TITLE, LIST_STARTS_WITH, NONE_WOULD_STOP, REMOVE_CONFIRM, SWITCH_OFF_CONFIRM,
  SWITCH_ON_CONFIRM, WOULD_STOP, removeFromList,
} from '../limit/limit-copy'
import { CANNOT_RUN_PATH } from '../agents/agent-move-types'
import { useAgentsCannotRun } from '../agents/use-agents-cannot-run'
import { LimitSection } from '../limit/limit-section'
import type { LimitAgent, LimitChange, LimitRead } from '../limit/limit-types'
import { MANAGERS_ONLY } from '../models-copy'
import { NOBODY_STOPPED } from './models-world'

const WAIT = { timeout: 3000 }
const DEFAULT = { provider: 'openrouter', model_id: 'gpt-in', inside: true }
const LISTED = { provider: 'openrouter', provider_label: 'OpenRouter', model_id: 'gpt-in', display_name: 'GPT In' }
const ANALYST: LimitAgent = { agent_id: 4, name: 'Analyst', provider: 'openrouter', model_id: 'gpt-out' }
const OPENROUTER = group({ provider: 'openrouter', label: 'OpenRouter', who_pays: 'credits' })
const REFUSAL = 'Nothing was changed: Analyst could not be moved to gpt-in: no key.'

let limit: LimitRead

function read(changes: Partial<LimitRead> = {}): LimitRead {
  return { limited: false, can_change: true, models: [LISTED], default: DEFAULT, ...changes }
}

function change(done: boolean, wouldStop: LimitAgent[], moved: LimitAgent[] = []): LimitChange {
  return { done, preview: { would_stop: wouldStop, default: DEFAULT, move_offered: true, no_move_reason: null }, moved, limit }
}

function answerGet(path: string): Promise<unknown> {
  const url = new URL(path, 'http://core.test')
  if (url.pathname === '/api/models/limit/models') return Promise.resolve(limit)
  if (url.pathname === CANNOT_RUN_PATH) return Promise.resolve(NOBODY_STOPPED)
  if (url.pathname === '/api/marketplace/llm/catalog') return Promise.resolve(answer([], [OPENROUTER]))
  return Promise.reject(new Error(`unexpected ${path}`))
}

/** A screen that shows the agents that cannot run, beside the section: it is read again after a change. */
function CannotRunProbe() {
  useAgentsCannotRun()
  return null
}

function cannotRunReads(): number {
  return api.get.mock.calls.filter(([path]) => String(path).startsWith(CANNOT_RUN_PATH)).length
}

function renderSection(canManage = true) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return render(<><LimitSection canManage={canManage} /><CannotRunProbe /></>, { wrapper })
}

async function limitSwitch(): Promise<HTMLElement> {
  return screen.findByRole('switch', { name: LIMIT_TITLE }, WAIT)
}

async function dialog(): Promise<HTMLElement> {
  return screen.findByTestId('limit-change-dialog', {}, WAIT)
}

beforeEach(() => {
  who.role = 'owner'
  limit = read()
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
  Object.values(api).forEach((fn) => fn.mockReset())
  api.get.mockImplementation(answerGet)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('who sees what', () => {
  it('an editor reads the state and the list, with no switch and no buttons', async () => {
    who.role = 'editor'
    limit = read({ limited: true, can_change: false })
    renderSection(false)
    await waitFor(() => expect(screen.getByTestId('limit-state')).toHaveTextContent(LIMIT_ON), WAIT)
    expect(within(await screen.findByTestId('limit-list', {}, WAIT)).getByText('GPT In')).toBeInTheDocument()
    await waitFor(() => expect(screen.getByTestId('limit-model')).toHaveTextContent('OpenRouter · Paid with credits'), WAIT)
    expect(screen.queryByRole('switch')).toBeNull()
    expect(screen.queryByRole('button')).toBeNull()
    expect(screen.getByTestId('limit-managers-only')).toHaveTextContent(MANAGERS_ONLY)
  })

  it('an owner whose route says no change is allowed gets no switch either', async () => {
    limit = read({ can_change: false })
    renderSection(true)
    await waitFor(() => expect(screen.getByTestId('limit-state')).toHaveTextContent(LIMIT_OFF), WAIT)
    expect(screen.queryByRole('switch')).toBeNull()
  })
})

describe('switching it on', () => {
  it('shows the agents that would stop before anything is confirmed, then confirms with the move chosen', async () => {
    api.put.mockImplementation((_path: string, body: { confirm: boolean }) =>
      Promise.resolve(body.confirm ? change(true, [ANALYST], [ANALYST]) : change(false, [ANALYST])))
    renderSection()
    fireEvent.click(await limitSwitch())

    const shown = await dialog()
    expect(api.put).toHaveBeenCalledTimes(1)
    expect(api.put).toHaveBeenLastCalledWith('/api/models/limit/switch', { limited: true, confirm: false, move_agents: false })
    expect(within(shown).getByTestId('would-stop')).toHaveTextContent(WOULD_STOP)
    expect(within(shown).getByTestId('would-stop')).toHaveTextContent(/Analyst · gpt-out on openrouter/i)

    // the provider's label comes from a read that loads beside the dialog: match the one box, not its words
    fireEvent.click(within(shown).getByRole('checkbox'))
    fireEvent.click(within(shown).getByRole('button', { name: SWITCH_ON_CONFIRM }))
    await waitFor(() => expect(api.put).toHaveBeenLastCalledWith(
      '/api/models/limit/switch', { limited: true, confirm: true, move_agents: true }), WAIT)
    await waitFor(() => expect(screen.queryByTestId('limit-change-dialog')).toBeNull(), WAIT)
  })

  it('with no agent affected, still says what happens and how the list starts', async () => {
    api.put.mockResolvedValue(change(false, []))
    renderSection()
    fireEvent.click(await limitSwitch())
    const shown = await dialog()
    expect(within(shown).getByTestId('none-would-stop')).toHaveTextContent(NONE_WOULD_STOP)
    expect(within(shown).getByTestId('list-starts')).toHaveTextContent(LIST_STARTS_WITH)
    expect(within(shown).getByTestId('list-starts')).toHaveTextContent('GPT In on OpenRouter')
    expect(within(shown).queryByRole('checkbox')).toBeNull()
  })

  it('shows a refused confirm in the route’s own sentence, and keeps the dialog open', async () => {
    api.put.mockImplementation((_path: string, body: { confirm: boolean }) =>
      (body.confirm ? Promise.reject(new Error(REFUSAL)) : Promise.resolve(change(false, [ANALYST]))))
    renderSection()
    fireEvent.click(await limitSwitch())
    const shown = await dialog()
    fireEvent.click(within(shown).getByRole('button', { name: SWITCH_ON_CONFIRM }))
    expect(await within(shown).findByRole('alert', {}, WAIT)).toHaveTextContent(REFUSAL)
    expect(screen.getByTestId('limit-change-dialog')).toBeInTheDocument()
  })
})

describe('after a change', () => {
  it('reads the agents that cannot run again, which the limit decides', async () => {
    api.put.mockImplementation((_path: string, body: { confirm: boolean }) => Promise.resolve(change(body.confirm, [])))
    renderSection()
    await waitFor(() => expect(cannotRunReads()).toBe(1), WAIT)
    fireEvent.click(await limitSwitch())
    fireEvent.click(within(await dialog()).getByRole('button', { name: SWITCH_ON_CONFIRM }))
    await waitFor(() => expect(cannotRunReads()).toBe(2), WAIT)
  })
})

describe('switching it off', () => {
  it('asks one plain confirm, then switches it off', async () => {
    limit = read({ limited: true })
    api.put.mockResolvedValue(change(true, []))
    renderSection()
    fireEvent.click(await limitSwitch())
    const shown = await dialog()
    expect(api.put).not.toHaveBeenCalled()
    fireEvent.click(within(shown).getByRole('button', { name: SWITCH_OFF_CONFIRM }))
    await waitFor(() => expect(api.put).toHaveBeenCalledWith(
      '/api/models/limit/switch', { limited: false, confirm: true, move_agents: false }), WAIT)
  })
})

describe('the list', () => {
  it('taking a model off previews the agents, then confirms', async () => {
    limit = read({ limited: true })
    api.post.mockImplementation((_path: string, body: { confirm: boolean }) =>
      Promise.resolve(body.confirm ? change(true, [ANALYST]) : change(false, [ANALYST])))
    renderSection()
    fireEvent.click(await screen.findByRole('button', { name: removeFromList('GPT In', 'OpenRouter') }, WAIT))

    const shown = await dialog()
    const route = { provider: 'openrouter', model_id: 'gpt-in' }
    expect(api.post).toHaveBeenLastCalledWith('/api/models/limit/models/remove', { models: [route], confirm: false, move_agents: false })
    expect(within(shown).getByTestId('would-stop')).toHaveTextContent('Analyst')
    fireEvent.click(within(shown).getByRole('button', { name: REMOVE_CONFIRM }))
    await waitFor(() => expect(api.post).toHaveBeenLastCalledWith(
      '/api/models/limit/models/remove', { models: [route], confirm: true, move_agents: false }), WAIT)
  })

  it('a refused preview is shown in the route’s own sentence, and no dialog opens', async () => {
    limit = read({ limited: true })
    api.post.mockRejectedValue(new Error('gpt-in on OpenRouter is not on this workspace’s list.'))
    renderSection()
    fireEvent.click(await screen.findByRole('button', { name: removeFromList('GPT In', 'OpenRouter') }, WAIT))
    expect(await screen.findByTestId('limit-refusal', {}, WAIT)).toHaveTextContent('is not on this workspace’s list.')
    expect(screen.queryByTestId('limit-change-dialog')).toBeNull()
  })

  it('"Add models" offers what is not on the list, and adds the ticked models', async () => {
    limit = read({ limited: true })
    api.post.mockResolvedValue(read({ limited: true }))
    renderSection()
    fireEvent.click(await screen.findByRole('button', { name: ADD_MODELS }, WAIT))
    const form = await screen.findByTestId('limit-add-dialog', {}, WAIT)
    const picker = within(form).getByTestId('multi-picker')
    expect(picker).toHaveAttribute('data-hidden', 'gpt-in')
    expect(picker).toHaveAttribute('data-tickable', 'outside_limit')
    fireEvent.click(picker)
    fireEvent.click(within(form).getByRole('button', { name: 'Add 1 model' }))
    await waitFor(() => expect(api.post).toHaveBeenCalledWith(
      '/api/models/limit/models', { models: [{ provider: 'openrouter', model_id: 'gpt-out' }] }), WAIT)
  })
})
