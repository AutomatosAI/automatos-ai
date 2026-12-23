/**
 * PRD-307 §4.3 — what the tests of "Versions and tests" and of the pages that open it share: a fake server for one
 * workspace prompt behind `apiClient.request`, and `next/dynamic` as React.lazy. Each test file mocks its modules
 * itself (vi.mock is hoisted per file).
 */
import type { ComponentType } from 'react'
import { createElement, lazy, Suspense } from 'react'
import type { Mock } from 'vitest'

import { CASE, CHANGES, ESTIMATE, RUN_DONE, runWith, versionsWith } from '@/components/settings/sections/prompts/__tests__/prompts-fixtures'
import type { WorkspacePrompt } from '@/lib/api/workspace-prompts'

export const PERSONA_AT = '/api/workspace-prompts/agent_persona/12'
export const IN_USE = 'You are a careful clerk.'
/** What the server answers with when a draft was saved: a version the reads then have too. */
export const DRAFT_ID = 'v13'

export function promptAnswer(overrides: Partial<WorkspacePrompt> = {}): WorkspacePrompt {
  return {
    target_kind: 'agent_persona', target_id: '12', name: 'Ada', content: IN_USE, active_version_number: 12,
    draft_version_number: 13, version_count: 3, case_keys: ['message'], max_chars: 40_000, needs_passing_test: false,
    ...overrides,
  }
}

type Answers = Readonly<Record<string, unknown>>

/** The routes of the prompt at `at`, by "METHOD path"; `overrides` wins, and an Error rejects. */
export function servePrompt(request: Mock, at: string, overrides: Answers = {}): void {
  const answers: Answers = {
    [`GET ${at}`]: promptAnswer(),
    [`GET ${at}/versions`]: versionsWith(RUN_DONE),
    [`GET ${at}/changes`]: CHANGES,
    [`GET ${at}/cases`]: [CASE],
    [`GET ${at}/runs`]: [RUN_DONE],
    [`GET ${at}/runs/r1`]: runWith({}),
    [`GET ${at}/runs/estimate?version_id=${DRAFT_ID}`]: ESTIMATE,
    [`POST ${at}/versions`]: versionsWith(null)[0],
    [`POST ${at}/versions/${DRAFT_ID}/activate`]: { ...versionsWith(null)[0], status: 'active' },
    [`POST ${at}/rollback`]: { ...versionsWith(null)[2], id: 'v14', version_number: 14, status: 'active' },
    ...overrides,
  }
  request.mockImplementation((path: string, init?: { method?: string }) => {
    const key = `${init?.method ?? 'GET'} ${path}`
    if (!(key in answers)) return Promise.reject(new Error(`unmocked ${key}`))
    const answer = answers[key]
    return answer instanceof Error ? Promise.reject(answer) : Promise.resolve(answer)
  })
}

/** The body the first call of `method path` sent. */
export function sent(request: Mock, method: string, path: string): unknown {
  const call = request.mock.calls.find(([to, init]) => to === path && init?.method === method)
  return call ? JSON.parse(call[1].body) : undefined
}

/** `next/dynamic` as React.lazy: the module loads when the component first renders. */
export function dynamicAsLazy(load: () => Promise<ComponentType<Record<string, unknown>>>) {
  const Lazy = lazy(async () => ({ default: await load() }))
  return function Dynamic(props: Record<string, unknown>) {
    return createElement(Suspense, { fallback: null }, createElement(Lazy, props))
  }
}
