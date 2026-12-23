/**
 * PRD-293 US-404 — what the Auto section's tests share: the read of Auto's settings, the workspace's Proactive
 * Auto settings, a catalogue answer, a heartbeat history, a fake server behind the mocked apiClient, and a render
 * inside a fresh query client. Each test file mocks its modules itself (vi.mock is hoisted per file).
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render } from '@testing-library/react'
import type { Mock } from 'vitest'

import { CATALOG_PATH } from '@/components/models/catalog-query'
import { AutoSection } from '../auto-section'
import type { AutoRead } from '../auto-values'
import { MODEL, PROVIDER, autoRead } from './auto-read-fixture'

export { autoRead } from './auto-read-fixture'

export const ROUTE = '/api/workspaces/current/orchestrator'
export const RESET_ROUTE = `${ROUTE}/reset`
export const PROACTIVE_ROUTE = '/api/proactive/settings'
export const HISTORY_ROUTE = '/api/heartbeat/orchestrator/history?limit=1'
export const RUN_ROUTE = '/api/heartbeat/orchestrator/run'

export interface FakeApi {
  readonly get: Mock
  readonly put: Mock
  readonly post: Mock
  readonly request: Mock
}

const CAPS = {
  max_model_runs_per_day: 40, max_suggestions_per_run: 3, max_new_per_person_per_day: 5, max_open_per_person: 10,
  max_open_per_agent: 5, min_interval_minutes: 30, max_interval_minutes: 240,
}
const PLATFORM_CAPS = {
  max_model_runs_per_day: 48, max_suggestions_per_run: 5, max_new_per_person_per_day: 10, max_open_per_person: 20,
  max_open_per_agent: 10, min_interval_minutes: 15, max_interval_minutes: 1440,
}

export function proactiveAnswer(overrides: Record<string, unknown> = {}) {
  return { enabled: true, caps: CAPS, platform_caps: PLATFORM_CAPS, effective_mode: 'live', ...overrides }
}

/** A catalogue answer for Auto's model: whether the server sends it a thinking level. */
export function catalogueAnswer(takes: boolean) {
  return {
    models: [{ model_id: MODEL, serving_provider: PROVIDER, supports_reasoning: takes, takes_thinking_level: takes }],
    total: 1,
    provider_groups: [],
  }
}

export const HISTORY = {
  results: [{
    id: 7, status: 'success', findings: [{ check: 'llm_analysis', detail: 'Nothing needed attention.' }],
    actions_taken: [], tokens_used: 120, created_at: '2026-12-05T14:30:00Z',
  }],
  total: 1,
}

export interface Served {
  readonly read?: AutoRead | Error
  readonly catalogue?: unknown
  readonly proactive?: unknown
  /** The heartbeat history's answer, or its failure; the fixture's HISTORY by default. */
  readonly history?: unknown
  /** Run now's answer, or its refusal; a success by default. */
  readonly run?: unknown
}

function answerOf(reply: unknown): Promise<unknown> {
  return reply instanceof Error ? Promise.reject(reply) : Promise.resolve(reply)
}

type CapsChange = Readonly<Record<string, number | null>>

/** What the settings route answers after a change: a cap sent as null is back at the platform's. */
function proactiveAfter(change: { readonly enabled?: boolean; readonly caps?: CapsChange }) {
  const caps = Object.fromEntries(Object.entries(CAPS).map(([name, value]) => {
    const asked = change.caps?.[name]
    return [name, asked === undefined ? value : asked ?? PLATFORM_CAPS[name as keyof typeof PLATFORM_CAPS]]
  }))
  return proactiveAnswer({ enabled: change.enabled ?? true, caps })
}

/** The fake server: each route answers what the test gave it, or the fixture's answer. */
export function serve(api: FakeApi, served: Served = {}): void {
  const read = served.read ?? autoRead()
  api.get.mockImplementation((path: string) => {
    if (path === ROUTE) return answerOf(read)
    if (path.startsWith(CATALOG_PATH)) return answerOf(served.catalogue ?? catalogueAnswer(true))
    if (path === '/api/workspaces/current/integrations') return Promise.resolve({})
    if (path === '/api/channels') return Promise.resolve([{ id: 'c-1', platform: 'telegram' }])
    return Promise.reject(new Error(`unmocked GET ${path}`))
  })
  api.request.mockImplementation((path: string, init?: { method?: string }) => {
    if (path === PROACTIVE_ROUTE) return answerOf(served.proactive ?? proactiveAnswer())
    if (path === HISTORY_ROUTE) return answerOf(served.history ?? HISTORY)
    if (path === RUN_ROUTE && init?.method === 'POST') return answerOf(served.run ?? { status: 'success' })
    return Promise.reject(new Error(`unmocked ${init?.method ?? 'GET'} ${path}`))
  })
  api.put.mockImplementation((path: string, body: { readonly enabled?: boolean; readonly caps?: CapsChange }) => {
    if (path === ROUTE) return Promise.resolve({ status: 'saved', orchestrator: {} })
    if (path === PROACTIVE_ROUTE) return Promise.resolve(proactiveAfter(body))
    return Promise.reject(new Error(`unmocked PUT ${path}`))
  })
}

/** The paths the fake server was asked for with `method`. */
export function asked(api: FakeApi, method: 'get' | 'request'): readonly string[] {
  return api[method].mock.calls.map(([path]) => String(path))
}

export function renderAuto(readOnly: boolean, extra: ReactNode = null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <AutoSection isOperator={false} readOnly={readOnly} />
      {extra}
    </QueryClientProvider>,
  )
}
