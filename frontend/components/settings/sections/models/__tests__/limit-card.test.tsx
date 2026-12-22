/**
 * PRD-293 US-405 (PRD-287 US-401, §4.5 item 5, D2, D21) — Settings → Models' card "Limit this workspace to chosen
 * models" (`limit-card.tsx`), rendered for real over an apiClient double that answers the limit's routes in their
 * wire shapes (`orchestrator/api/model_limit.py`: LimitOut, ChangeOut).
 *
 * - A reader reads the state and the list as text, with who can change it: no switch, no buttons. An owner whose
 *   route says no change is allowed gets no switch either.
 * - Switching on shows the preview's agents before anything is confirmed, then confirms with the move chosen;
 *   with no agent affected the dialog still says how the list starts.
 * - Taking a model off previews, then confirms. Switching off is one plain confirm.
 * - A route's refusal is shown in its own sentence. "Add models" sends the ticked models to the add route.
 * - The card carries the anchor `#model-limit` the model popup links to (the shell opens it and scrolls to it).
 * - Closed, the card says "Off" or "On, N models" (PRD-315 1.1); most tests here draw it open.
 *
 * The provider labels and groups come from the section's catalogue read, passed in as `summary`. The
 * several-at-once form is a stand-in here (it has its own tests in components/models): it ticks one model.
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
import { CANNOT_RUN_PATH } from '@/components/settings/models/agents/agent-move-types'
import type { CannotRunRead } from '@/components/settings/models/agents/agent-move-types'
import { useAgentsCannotRun } from '@/components/settings/models/agents/use-agents-cannot-run'
import {
  ADD_MODELS, LIMIT_OFF, LIMIT_ON, LIMIT_TITLE, LIST_STARTS_WITH, NONE_WOULD_STOP, REMOVE_CONFIRM, SWITCH_OFF_CONFIRM,
  SWITCH_ON_CONFIRM, WOULD_STOP, removeFromList,
} from '@/components/settings/models/limit/limit-copy'
import type { LimitAgent, LimitChange, LimitRead } from '@/components/settings/models/limit/limit-types'
import type { ModelsSummaryAnswer } from '@/components/settings/models/models-summary'
import { MODELS_LIMIT_ANCHOR } from '@/lib/settings/models-links'
import { MANAGERS_ONLY, limitOnLine } from '../copy'
import { LimitCard } from '../limit-card'

const WAIT = { timeout: 3000 }
const DEFAULT = { provider: 'openrouter', model_id: 'gpt-in', inside: true }
const LISTED = { provider: 'openrouter', provider_label: 'OpenRouter', model_id: 'gpt-in', display_name: 'GPT In' }
const ANALYST: LimitAgent = { agent_id: 4, name: 'Analyst', provider: 'openrouter', model_id: 'gpt-out' }
const OPENROUTER = group({ provider: 'openrouter', label: 'OpenRouter', who_pays: 'credits' })
const SUMMARY = answer([], [OPENROUTER]) as ModelsSummaryAnswer
const REFUSAL = 'Nothing was changed: Analyst could not be moved to gpt-in: no key.'
const NOBODY_STOPPED: CannotRunRead = {
  agents: [], total: 0, more: 0, listed_max: 100, running_by_fallback: [], limited: false,
}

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
  return Promise.reject(new Error(`unexpected ${path}`))
}

/** A screen that shows the agents that cannot run, beside the card: it is read again after a change. */
function CannotRunProbe() {
  useAgentsCannotRun()
  return null
}

function cannotRunReads(): number {
  return api.get.mock.calls.filter(([path]) => String(path).startsWith(CANNOT_RUN_PATH)).length
}

function renderCard(readOnly = false, open = true) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  const opening = { open, onOpenChange: vi.fn() }
  return render(<><LimitCard readOnly={readOnly} summary={SUMMARY} opening={opening} /><CannotRunProbe /></>, { wrapper })
}

async function limitSwitch(): Promise<HTMLElement> {
  return screen.findByRole('switch', { name: LIMIT_TITLE }, WAIT)
}

async function dialog(): Promise<HTMLElement> {
  return screen.findByTestId('limit-change-dialog', {}, WAIT)
}

/** The switch row's state as text, drawn when the person cannot change it. */
function stateText(): HTMLElement {
  return within(screen.getByTestId('limit-switch')).getByTestId('setting-row-value')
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
    renderCard(true)
    await waitFor(() => expect(stateText()).toHaveTextContent(LIMIT_ON), WAIT)
    expect(within(await screen.findByTestId('limit-list', {}, WAIT)).getByText('GPT In')).toBeInTheDocument()
    await waitFor(() => expect(screen.getByTestId('limit-model')).toHaveTextContent('OpenRouter · Paid with credits'), WAIT)
    expect(screen.queryByRole('switch')).toBeNull()
    // The card's own header is a button too: it opens and closes the card, and changes nothing.
    expect(screen.queryAllByRole('button').filter((button) => !button.hasAttribute('aria-expanded'))).toHaveLength(0)
    expect(within(screen.getByTestId('limit-switch')).getByTestId('setting-row-locked')).toHaveTextContent(MANAGERS_ONLY)
  })

  it('an owner whose route says no change is allowed gets no switch either', async () => {
    limit = read({ can_change: false })
    renderCard(false)
    await waitFor(() => expect(stateText()).toHaveTextContent(LIMIT_OFF), WAIT)
    expect(screen.queryByRole('switch')).toBeNull()
  })

  it('carries the anchor the model popup links to', async () => {
    renderCard()
    await limitSwitch()
    expect(document.getElementById(MODELS_LIMIT_ANCHOR)).toBe(screen.getByTestId('model-limit'))
  })
})

describe('the closed card', () => {
  it('says the limit is off, and draws no switch', async () => {
    renderCard(false, false)
    await waitFor(() => expect(screen.getByTestId('card-summary')).toHaveTextContent(LIMIT_OFF), WAIT)
    expect(screen.queryByRole('switch')).toBeNull()
  })

  it('says how many models are on the list while it is on', async () => {
    limit = read({ limited: true })
    renderCard(false, false)
    await waitFor(() => expect(screen.getByTestId('card-summary')).toHaveTextContent(limitOnLine(1)), WAIT)
    expect(limitOnLine(1)).toBe('On, 1 model')
    expect(limitOnLine(6)).toBe('On, 6 models')
  })
})

describe('switching it on', () => {
  it('shows the agents that would stop before anything is confirmed, then confirms with the move chosen', async () => {
    api.put.mockImplementation((_path: string, body: { confirm: boolean }) =>
      Promise.resolve(body.confirm ? change(true, [ANALYST], [ANALYST]) : change(false, [ANALYST])))
    renderCard()
    fireEvent.click(await limitSwitch())

    const shown = await dialog()
    expect(api.put).toHaveBeenCalledTimes(1)
    expect(api.put).toHaveBeenLastCalledWith('/api/models/limit/switch', { limited: true, confirm: false, move_agents: false })
    expect(within(shown).getByTestId('would-stop')).toHaveTextContent(WOULD_STOP)
    expect(within(shown).getByTestId('would-stop')).toHaveTextContent(/Analyst · gpt-out on openrouter/i)

    fireEvent.click(within(shown).getByRole('checkbox'))
    fireEvent.click(within(shown).getByRole('button', { name: SWITCH_ON_CONFIRM }))
    await waitFor(() => expect(api.put).toHaveBeenLastCalledWith(
      '/api/models/limit/switch', { limited: true, confirm: true, move_agents: true }), WAIT)
    await waitFor(() => expect(screen.queryByTestId('limit-change-dialog')).toBeNull(), WAIT)
  })

  it('with no agent affected, still says what happens and how the list starts', async () => {
    api.put.mockResolvedValue(change(false, []))
    renderCard()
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
    renderCard()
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
    renderCard()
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
    renderCard()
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
    renderCard()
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
    renderCard()
    fireEvent.click(await screen.findByRole('button', { name: removeFromList('GPT In', 'OpenRouter') }, WAIT))
    expect(await screen.findByTestId('limit-refusal', {}, WAIT)).toHaveTextContent('is not on this workspace’s list.')
    expect(screen.queryByTestId('limit-change-dialog')).toBeNull()
  })

  it('"Add models" offers what is not on the list, and adds the ticked models', async () => {
    limit = read({ limited: true })
    api.post.mockResolvedValue(read({ limited: true }))
    renderCard()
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
