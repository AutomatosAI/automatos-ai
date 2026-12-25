/**
 * F242 (night 7b): an edit in the playbook editor keeps the settings the editor
 * does not show.
 *
 * Playbook 113 "Weekly Instagram posts" was set to wait for the owner (Auto set
 * execution_config.wait_for_me), and its daily 20:25 timer was switched off with
 * enabled: false, on UK time (Europe/London). The editor's save rebuilt both
 * configs from its own fields, so editing the name dropped "wait for me",
 * switched the timer back on and reset its zone (and emptied the tags). These
 * tests run the real hook and the real apiClient against a fake backend, and
 * check the save that reached it.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { renderHook, act } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'

import type { PlaybookFormValues } from '@/components/workflows/create-playbook-modal'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))

import { toast } from 'sonner'
import { formStepsFromApi, usePlaybookForm, type ApiPlaybookStep } from '@/hooks/use-playbook-form'
import { defaultGate, gateTargets, regateAfterEdit } from '@/components/workflows/review-gate/gate-rules'

const ADDRESS = 'custom-14896903'
const CAPTIONS = 'Write the two Instagram captions for this week.'
const STORED = {
  id: 113,
  template_id: ADDRESS,
  name: 'Weekly Instagram posts',
  description: 'Two captions a week.',
  tags: ['socials'],
  steps: [{ step_id: 's1', order: 1, agent_id: 324, prompt_template: CAPTIONS, error_handling: 'stop' }],
  execution_config: {
    mode: 'sequential', max_retries: 3, per_step_timeout: 120, total_timeout: 600, auto_learning: true,
    memory_isolation: 'shared', wait_for_me: true,
  },
  schedule_config: { type: 'cron', cron_expression: '25 20 * * *', timezone: 'Europe/London', enabled: false },
}

const server = vi.hoisted(() => ({
  saves: [] as Array<Record<string, any>>, refuse: null as string | null, declared: {} as Record<string, unknown>,
}))

function answer(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

/** The backend's playbook 113: read it, save it. */
async function backend(url: string, init?: RequestInit): Promise<Response> {
  const path = new URL(url, 'http://app.test').pathname
  if (path !== `/api/workflow-recipes/${ADDRESS}`) throw new Error(`unexpected ${init?.method ?? 'GET'} ${path}`)
  if (init?.method === 'PUT') {
    if (server.refuse) return answer({ detail: server.refuse }, 400)
    const body = JSON.parse(String(init.body))
    server.saves.push(body)
    return answer({ message: 'Recipe updated successfully.', recipe: { ...STORED, ...body } })
  }
  return answer({ ...STORED, ...server.declared })
}

/** Playbook 113 in the editor, the way the Playbooks tab's Edit fills it in. */
function inTheEditor(changes: Partial<PlaybookFormValues> = {}): PlaybookFormValues {
  return {
    name: STORED.name,
    description: STORED.description,
    inputs: '{}',
    outputs: '{}',
    steps: [{ step_id: 's1', order: 1, agent_id: '324', prompt_template: CAPTIONS, error_handling: 'stop', pre_exec: '' }],
    execution_config: {
      mode: 'sequential', max_retries: 3, timeout_per_step: 120000, total_timeout: 600000, auto_learning: true,
      parallel_limit: 5, memory_isolation: 'shared',
    },
    schedule_config: { type: 'cron', cron_expression: '25 20 * * *', trigger_config: {} },
    ...changes,
  }
}

/** One edit's save, through the real hook; resolves to its onSuccess callback. */
async function attempt(values: PlaybookFormValues) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: React.ReactNode }) =>
    React.createElement(QueryClientProvider, { client }, children)
  const { result } = renderHook(() => usePlaybookForm(), { wrapper })
  const done = vi.fn()
  await act(async () => {
    await result.current.updatePlaybook(ADDRESS, values, done)
  })
  return done
}

async function saved(values: PlaybookFormValues) {
  const done = await attempt(values)
  expect(done).toHaveBeenCalledTimes(1)
  expect(server.saves).toHaveLength(1)
  return server.saves[0]
}

beforeEach(() => {
  server.saves = []
  server.refuse = null
  server.declared = {}
  vi.mocked(toast.error).mockClear()
  vi.stubGlobal('fetch', vi.fn(backend))
})
afterEach(() => {
  vi.unstubAllGlobals()
})

describe('an edit keeps what the editor does not show', () => {
  it('a new name keeps "wait for me" and the switched-off timer on UK time', async () => {
    const body = await saved(inTheEditor({ name: 'Weekly Instagram posts (Huila)' }))

    expect(body.name).toBe('Weekly Instagram posts (Huila)')
    expect(body.execution_config).toMatchObject({ wait_for_me: true, max_retries: 3, per_step_timeout: 120 })
    expect(body.schedule_config).toEqual(
      { type: 'cron', cron_expression: '25 20 * * *', timezone: 'Europe/London', enabled: false })
    expect(body).not.toHaveProperty('tags')            // the edit emptied them
    expect(body).not.toHaveProperty('is_public')
    expect(body).not.toHaveProperty('template_id')
  })

  it('what the editor does change still wins', async () => {
    const body = await saved(inTheEditor({
      execution_config: { ...inTheEditor().execution_config, max_retries: 1 },
      schedule_config: { type: 'cron', cron_expression: '0 9 * * 1', trigger_config: {} },
    }))

    expect(body.execution_config).toMatchObject({ max_retries: 1, wait_for_me: true })
    expect(body.schedule_config).toMatchObject({ cron_expression: '0 9 * * 1', timezone: 'Europe/London', enabled: false })
  })
})

/** The server keeps a field an edit does not name, so what was all removed has to be sent as empty. */
describe('the inputs in an edit', () => {
  it.each(['inputs', 'outputs'])('are sent empty once every one is removed (%s)', async (field) => {
    server.declared = { [field]: { topic: { type: 'string' } } }
    const body = await saved(inTheEditor({ [field]: '{}' }))
    expect(body[field]).toEqual({})
  })

  it.each([[null], [undefined]])('are not sent for a Playbook that never declared any (%s)', async (none) => {
    server.declared = { inputs: none, outputs: none }
    const body = await saved(inTheEditor({ description: 'Three captions a week.' }))
    expect(body.description).toBe('Three captions a week.')
    expect(body).not.toHaveProperty('inputs')
    expect(body).not.toHaveProperty('outputs')
  })

  it('are sent as the editor holds them', async () => {
    const inputs = { topic: { type: 'string', description: 'What about', required: true } }
    const body = await saved(inTheEditor({ inputs: JSON.stringify(inputs) }))
    expect(body.inputs).toEqual(inputs)
  })

  it('are not sent when the editor holds no text for them', async () => {
    const body = await saved(inTheEditor({ inputs: '' }))
    expect(body).not.toHaveProperty('inputs')
  })
})

/** PRD-319 US-103: the editor's "Timer is on" switch saves `enabled`. */
describe('the timer switch', () => {
  it.each([true, false])('saves enabled: %s', async (enabled) => {
    const body = await saved(inTheEditor({
      schedule_config: { type: 'cron', cron_expression: '25 20 * * *', trigger_config: {}, enabled },
    }))
    expect(body.schedule_config).toMatchObject({ enabled, timezone: 'Europe/London' })
  })
})

/**
 * PRD-298 US-201: a step's review gate goes to and from the editor in the API's shape
 * (`review_gate: { send_back_to, max_loops }`, no key at all on a step without one), and the
 * editor never sends a gate the backend would refuse.
 */
describe('a review gate in the editor', () => {
  const REVIEW = 'Check the two captions against the brief.'
  const GATED: ApiPlaybookStep[] = [
    { step_id: 's1', order: 1, agent_id: 324, prompt_template: CAPTIONS, error_handling: 'stop' },
    {
      step_id: 's2', order: 2, agent_id: 325, prompt_template: REVIEW, error_handling: 'stop',
      review_gate: { send_back_to: 1, max_loops: 3 },
    },
  ]

  it('a stored gate loads into the form; a step without one has no review_gate key', () => {
    const steps = formStepsFromApi(GATED)
    expect(steps[1]).toMatchObject({ step_id: 's2', order: 2, agent_id: '325', prompt_template: REVIEW, error_handling: 'stop' })
    expect(steps[1].review_gate).toEqual({ send_back_to: 1, max_loops: 3 })
    expect(steps[0]).not.toHaveProperty('review_gate')
  })

  it('is saved in the API shape, and a step without one sends no key', async () => {
    const body = await saved(inTheEditor({ steps: formStepsFromApi(GATED) }))
    expect(body.steps[1].review_gate).toEqual({ send_back_to: 1, max_loops: 3 })
    expect(body.template_definition.steps[1].review_gate).toEqual({ send_back_to: 1, max_loops: 3 })
    expect(body.steps[0]).not.toHaveProperty('review_gate')
    expect(body.template_definition.steps[0]).not.toHaveProperty('review_gate')
  })

  it('moving the review above the step it sends back to clears the gate, and the save sends none', async () => {
    const loaded = formStepsFromApi(GATED)
    const moved = regateAfterEdit(loaded, [loaded[1], loaded[0]].map((s, i) => ({ ...s, order: i + 1 })))
    expect(moved.cleared).toEqual([1])
    const body = await saved(inTheEditor({ steps: moved.steps }))
    expect(body.steps.map((s: Record<string, unknown>) => 'review_gate' in s)).toEqual([false, false])
  })

  it('a broken gate that reaches the save is not sent: the save stops and names the step', async () => {
    const broken = formStepsFromApi([{ ...GATED[1], order: 1 }, { ...GATED[0], order: 2 }])
    const done = await attempt(inTheEditor({ steps: broken }))
    expect(done).not.toHaveBeenCalled()
    expect(server.saves).toHaveLength(0)
    expect(toast.error).toHaveBeenCalledWith('Validation Error', {
      description: expect.stringMatching(/^Step 1: .*earlier agent step/),
    })
  })

  it('with a document step at 2, the gate on step 3 can send the work back to step 1 only', () => {
    const steps = formStepsFromApi([
      GATED[0],
      { step_id: 'doc', order: 2, type: 'generate_document' },
      { step_id: 's3', order: 3, agent_id: 325, prompt_template: REVIEW, error_handling: 'stop' },
    ])
    expect(steps[1].type).toBe('generate_document')
    expect(steps[0]).not.toHaveProperty('type')
    expect(gateTargets(steps, steps[2]).map((s) => s.order)).toEqual([1])
    expect(gateTargets(steps, steps[1])).toEqual([])
    expect(defaultGate(steps, 2)).toEqual({ send_back_to: 1, max_loops: 2 })
  })

  it('a step made in the form sends no type key', async () => {
    const body = await saved(inTheEditor())
    expect(body.steps[0]).not.toHaveProperty('type')
    expect(body.template_definition.steps[0]).not.toHaveProperty('type')
  })

  it("a gate the server refuses shows the server's words", async () => {
    server.refuse = 'Step 2: review_gate.send_back_to must name an earlier agent step.'
    const done = await attempt(inTheEditor({ steps: formStepsFromApi(GATED) }))
    expect(done).not.toHaveBeenCalled()
    expect(toast.error).toHaveBeenCalledWith('Error Updating Playbook', { description: server.refuse })
  })
})

/**
 * PRD-319 US-107: the server answers a save with `recipe` (orchestrator/api/workflow_recipes.py), and the address of a
 * webhook Playbook is in it. The form keeps the new Playbook, so a second save changes it and makes no other.
 */
describe('a new webhook Playbook', () => {
  const MADE = 'weekly-instagram-posts-abc'
  const created = { message: 'Recipe created successfully', recipe: {
    id: 114, template_id: MADE, schedule_config: { type: 'trigger', trigger_config: {}, webhook_id: 'hook-made' } } }

  it('returns its address, and a second save is an update', async () => {
    const calls: string[] = []
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      const path = new URL(url, 'http://app.test').pathname
      calls.push(`${init?.method ?? 'GET'} ${path}`)
      return answer(init?.method === 'PUT' ? { ...created, message: 'Recipe updated successfully.' } : created)
    }))
    const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
    const wrapper = ({ children }: { children: React.ReactNode }) =>
      React.createElement(QueryClientProvider, { client }, children)
    const { result } = renderHook(() => usePlaybookForm(), { wrapper })
    const values = inTheEditor({ schedule_config: { type: 'trigger', cron_expression: '', trigger_config: {} } })
    const done = vi.fn()

    await act(async () => { await result.current.submitPlaybook(values, done) })

    expect(result.current.lastSavedWebhookId).toBe('hook-made')
    expect(done).toHaveBeenCalledWith('hook-made')

    await act(async () => { await result.current.submitPlaybook(values, done) })

    expect(calls.filter((c) => c.startsWith('POST'))).toHaveLength(1)
    expect(calls).toContain(`PUT /api/workflow-recipes/${MADE}`)
  })
})

/** PRD-319 US-107: a save answered after the form closed belongs to a Playbook the form no longer holds. */
describe('a save that is answered after the form closed', () => {
  const answered = { message: 'Recipe created successfully', recipe: {
    id: 114, template_id: 'first-abc', schedule_config: { type: 'trigger', trigger_config: {}, webhook_id: 'hook-first' } } }

  it.each([
    ['before the next one opens', false],
    ['after the next one has opened', true],
  ])('%s is not taken up, and the next new Playbook is made, not written over the first', async (_when, reopened) => {
    const calls: string[] = []
    const answers: Array<() => void> = []
    vi.stubGlobal('fetch', vi.fn((url: string, init?: RequestInit) => {
      calls.push(`${init?.method ?? 'GET'} ${new URL(url, 'http://app.test').pathname}`)
      if (answers.length > 0) return Promise.resolve(answer(answered))
      return new Promise<Response>((resolve) => answers.push(() => resolve(answer(answered))))
    }))
    const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
    const wrapper = ({ children }: { children: React.ReactNode }) =>
      React.createElement(QueryClientProvider, { client }, children)
    const { result, rerender } = renderHook(({ open }) => usePlaybookForm(open), { wrapper, initialProps: { open: true } })
    const values = inTheEditor({ schedule_config: { type: 'trigger', cron_expression: '', trigger_config: {} } })
    const done = vi.fn()

    let first!: Promise<void>
    act(() => { first = result.current.submitPlaybook(values, done) })
    await vi.waitFor(() => expect(answers).toHaveLength(1))
    rerender({ open: false })
    if (reopened) rerender({ open: true })
    await act(async () => { answers[0](); await first })
    if (!reopened) rerender({ open: true })

    expect(done).not.toHaveBeenCalled()
    expect(result.current.lastSavedWebhookId).toBeNull()
    await act(async () => { await result.current.submitPlaybook(values, done) })
    expect(calls.map((c) => c.split(' ')[0])).toEqual(['POST', 'POST'])
  })
})
