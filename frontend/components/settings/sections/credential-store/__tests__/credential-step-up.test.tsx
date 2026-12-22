/**
 * Settings → Credentials under step-up (orchestrator/api/credentials.py `MANAGERS_STEP_UP`).
 *
 * In SaaS the server refuses creating, editing or deleting a credential without a sign-in from the last few
 * minutes, with HTTP 403 and Clerk's reverification hint. The page sends those requests through `useStepUp`
 * (`useCredentialRequests`), so the person is asked to confirm it's them and the request is sent once more, instead
 * of a dead end ("Confirm it's you to continue…" with no way to confirm).
 *
 * As in api-keys-step-up.test.tsx: the real `apiClient` and lib/api/credentials run over a stubbed `fetch`, so the
 * hint travels the real error path, and `@clerk/nextjs` is a double of Clerk's `createReverificationHandler`.
 */
import { act, cleanup, renderHook } from '@testing-library/react'
import { isReverificationHint } from '@clerk/shared/authorization-errors'
import { ClerkRuntimeError } from '@clerk/shared/error'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type { CredentialType } from '@/lib/api/credentials'

const clerk = vi.hoisted(() => ({
  useReverification: vi.fn(),
  answer: 'confirm' as 'confirm' | 'close',
  prompts: 0,
}))

vi.mock('@clerk/nextjs', () => ({ useReverification: clerk.useReverification }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-a', loading: false, error: null }) }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/credentials',
  useSearchParams: () => new URLSearchParams(),
}))

type Fetcher = (...args: unknown[]) => Promise<unknown>

/** Clerk's createReverificationHandler, with the person's answer to the prompt scripted. */
function clerkReverification(fetcher: Fetcher) {
  return async (...args: unknown[]) => {
    const result = await fetcher(...args)
    if (!isReverificationHint(result)) return result
    clerk.prompts += 1
    if (clerk.answer === 'close') {
      throw new ClerkRuntimeError('User cancelled attempted verification', { code: 'reverification_cancelled' })
    }
    return fetcher(...args)
  }
}

// orchestrator/core/auth/step_up.py step_up_body(10).
const STEP_UP_BODY = {
  clerk_error: {
    type: 'forbidden',
    reason: 'reverification-error',
    metadata: { reverification: { level: 'first_factor', afterMinutes: 10 } },
  },
  code: 'step_up_required',
  detail: "Confirm it's you to continue: this action needs a sign-in from the last 10 minutes.",
}

const TYPE: CredentialType = {
  id: 7, name: 'postgres', display_name: 'PostgreSQL', category: 'database', icon: null, logo: null, description: null,
  schema_definition: [
    { displayName: 'Host', name: 'host', type: 'string', required: true },
    { displayName: 'Password', name: 'password', type: 'password', required: true },
  ],
  test_endpoint: null, documentation_url: null, is_system: true, is_active: true,
  created_at: '2026-09-01T00:00:00Z', updated_at: '2026-09-01T00:00:00Z',
}

const SAVED = { id: 1, name: 'Prod DB', credential_type_id: 7, connection_status: null }

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status })
}

interface Sent {
  readonly method: string
  readonly url: string
  readonly body: unknown
}

/** `fetch` for /api/credentials: each request takes the next answer (the last repeats). */
function stubCredentials(answers: Response[]): Sent[] {
  const sent: Sent[] = []
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    sent.push({ method: init?.method || 'GET', url: String(url), body: init?.body ? JSON.parse(String(init.body)) : null })
    const answer = answers.length > 1 ? answers.shift() : answers[0]
    return (answer as Response).clone()
  }))
  return sent
}

/** The add form, filled in for a PostgreSQL credential, in ``edition``, after the stubs. */
async function filledAddForm(edition: 'saas' | 'local', answers: Response[]) {
  const sent = stubCredentials(answers)
  vi.stubEnv('NEXT_PUBLIC_AUTH_EDITION', edition)
  const { useAddForm } = await import('../use-add-form')
  const messages = await import('@/lib/theme-host/api')
  const onCreated = vi.fn()
  const hook = renderHook(() => useAddForm([TYPE], onCreated))
  act(() => hook.result.current.chooseType('7'))
  act(() => hook.result.current.set({ name: 'Prod DB' }))
  act(() => hook.result.current.setField('host', 'db.example'))
  act(() => hook.result.current.setField('password', 'typed-in-the-test'))
  await act(async () => { await hook.result.current.create() })
  return { sent, onCreated, messages, form: hook.result.current }
}

/** Transform the modules under test once, so a cold first import never spends a test's time budget. */
const WARM_UP_MS = 60_000
beforeAll(async () => {
  await import('../use-add-form')
  await import('../credential-commands')
  vi.resetModules()
}, WARM_UP_MS)

beforeEach(() => {
  clerk.useReverification.mockReset()
  clerk.useReverification.mockImplementation(clerkReverification)
  clerk.answer = 'confirm'
  clerk.prompts = 0
  vi.spyOn(console, 'error').mockImplementation(() => {})
  vi.spyOn(console, 'log').mockImplementation(() => {})
})

afterEach(() => {
  cleanup()
  vi.unstubAllEnvs()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  vi.resetModules()
})

describe('Settings → Credentials, adding a credential (saas)', () => {
  it("a step-up 403 asks the person to confirm it's them, then creates it once more", async () => {
    const { sent, onCreated, form } = await filledAddForm('saas', [json(STEP_UP_BODY, 403), json(SAVED, 201)])

    expect(sent.map((r) => r.method)).toEqual(['POST', 'POST'])
    expect(sent[0].url.endsWith('/api/credentials/')).toBe(true)
    expect(sent[1].body).toEqual(sent[0].body)
    expect(clerk.prompts).toBe(1)
    expect(onCreated).toHaveBeenCalledWith(expect.objectContaining({ id: 1 }))
    expect(form.save.refused).toBeNull()
  })

  it('a closed prompt creates nothing and says so', async () => {
    clerk.answer = 'close'
    const { sent, onCreated, form, messages } = await filledAddForm('saas', [json(STEP_UP_BODY, 403)])

    expect(sent).toHaveLength(1)
    expect(onCreated).not.toHaveBeenCalled()
    expect(form.save.refused).toBe(messages.STEP_UP_CANCELLED_MESSAGE)
  })

  it('a refusal after the one retry says the confirmation failed', async () => {
    const { sent, form, messages } = await filledAddForm('saas', [json(STEP_UP_BODY, 403)])

    expect(sent).toHaveLength(2)
    expect(clerk.prompts).toBe(1)
    expect(form.save.refused).toBe(messages.STEP_UP_FAILED_MESSAGE)
  })

  it('a key caller (step_up_unavailable) is told why, with no prompt', async () => {
    const unavailable = { detail: { code: 'step_up_unavailable', message: 'keys cannot confirm it' } }
    const { sent, form } = await filledAddForm('saas', [json(unavailable, 403)])

    expect(sent).toHaveLength(1)
    expect(clerk.prompts).toBe(0)
    expect(form.save.refused).toBe('keys cannot confirm it')
  })
})

describe('Settings → Credentials, editing and deleting (saas)', () => {
  it('an edit and a delete each confirm it is the person, then go once more', async () => {
    const sent = stubCredentials([json(STEP_UP_BODY, 403), json(SAVED), json(STEP_UP_BODY, 403), new Response(null, { status: 204 })])
    vi.stubEnv('NEXT_PUBLIC_AUTH_EDITION', 'saas')
    const { useCredentialRequests } = await import('@/components/shared/credentials/use-credential-requests')
    const { saveSecret } = await import('../credential-commands')
    const { result } = renderHook(() => useCredentialRequests())

    await act(async () => { await saveSecret(result.current.update, 1, 'password', 'new-in-the-test') })
    await act(async () => { await result.current.remove(1) })

    expect(sent.map((r) => `${r.method} ${new URL(r.url, 'http://x').pathname}`)).toEqual([
      'PUT /api/credentials/1', 'PUT /api/credentials/1', 'DELETE /api/credentials/1', 'DELETE /api/credentials/1',
    ])
    expect(sent[1].body).toEqual({ credential_data: { password: 'new-in-the-test' } })
    expect(clerk.prompts).toBe(2)
  })
})

describe('Settings → Credentials, adding a credential (local edition)', () => {
  it('creates it once and never asks Clerk', async () => {
    const { sent, onCreated } = await filledAddForm('local', [json(SAVED, 201)])

    expect(sent).toHaveLength(1)
    expect(onCreated).toHaveBeenCalled()
    expect(clerk.useReverification).not.toHaveBeenCalled()
  })
})
