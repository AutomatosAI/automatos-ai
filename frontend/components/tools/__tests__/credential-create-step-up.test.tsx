/**
 * The Tools page's two other ways to create a credential, under step-up (orchestrator/api/credentials.py
 * `MANAGERS_STEP_UP`): the New In-Core Connection form (`ConnectorCredentialForm`) and a telemetry datasource's
 * inline "Create credential" (`InlineCreateCredential`). In SaaS a sign-in older than the limit is refused with
 * HTTP 403 and Clerk's reverification hint; both forms send the create through `useCredentialRequests`, so the
 * person confirms it's them and the create is sent once more, instead of showing the refusal with no way out.
 *
 * As in credential-step-up.test.tsx: the real `apiClient` and lib/api/credentials run over a stubbed `fetch`, and
 * `@clerk/nextjs` is a double of Clerk's `createReverificationHandler`.
 */
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { isReverificationHint } from '@clerk/shared/authorization-errors'
import { ClerkRuntimeError } from '@clerk/shared/error'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

const clerk = vi.hoisted(() => ({
  useReverification: vi.fn(),
  answer: 'confirm' as 'confirm' | 'close',
  prompts: 0,
}))

vi.mock('@clerk/nextjs', () => ({ useReverification: clerk.useReverification }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-a', loading: false, error: null }) }))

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

const CREATED = { id: 99, name: 'made-in-the-test' }
const TELEMETRY_TYPE = { id: 5, name: 'telemetry_bearer_token', display_name: 'Bearer token', schema_definition: [] }
const GITHUB_APP_TYPE = { id: 42, name: 'github_app', display_name: 'GitHub App', schema_definition: [] }

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status })
}

/** `fetch` for /api/credentials: reads of a type answer it; each POST takes the next answer (the last repeats). */
function stubCredentials(postAnswers: Response[]) {
  const posts: unknown[] = []
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    const path = new URL(String(url), 'http://x').pathname
    if ((init?.method || 'GET') !== 'POST') {
      return json(path.endsWith('/by-name/github_app') ? GITHUB_APP_TYPE : [TELEMETRY_TYPE])
    }
    posts.push(JSON.parse(String(init?.body)))
    const answer = postAnswers.length > 1 ? postAnswers.shift() : postAnswers[0]
    return (answer as Response).clone()
  }))
  vi.stubEnv('NEXT_PUBLIC_AUTH_EDITION', 'saas')
  return posts
}

async function saveConnection() {
  const { ConnectorCredentialForm } = await import('../connector-credential-form')
  const onCreated = vi.fn().mockResolvedValue(undefined)
  render(<ConnectorCredentialForm onCreated={onCreated} onCancel={vi.fn()} />)
  fireEvent.change(screen.getByLabelText('Connection Name'), { target: { value: 'acme-gh' } })
  fireEvent.change(screen.getByLabelText('App ID'), { target: { value: '12345' } })
  fireEvent.change(screen.getByLabelText('Installation ID'), { target: { value: '67890' } })
  fireEvent.change(screen.getByLabelText('Private Key (PEM)'), { target: { value: 'pem-typed-in-the-test' } })
  fireEvent.click(screen.getByRole('button', { name: /Save Connection/i }))
  return onCreated
}

async function saveInlineCredential() {
  const { InlineCreateCredential } = await import('../inline-create-credential')
  const onCreated = vi.fn()
  render(<InlineCreateCredential authMode="bearer" onCreated={onCreated} onCancel={vi.fn()} />)
  fireEvent.change(screen.getByPlaceholderText('e.g. Prod Prometheus Token'), { target: { value: 'Prom' } })
  fireEvent.change(screen.getByPlaceholderText('Secret token (stored encrypted)'), { target: { value: 'tok' } })
  fireEvent.click(screen.getByRole('button', { name: 'Save & Select Credential' }))
  return onCreated
}

/** Transform the modules under test once, so a cold first import never spends a test's time budget. */
const WARM_UP_MS = 60_000
beforeAll(async () => {
  await import('../connector-credential-form')
  await import('../inline-create-credential')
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

describe('Tools → New In-Core Connection under step-up (saas)', () => {
  it("a step-up 403 asks the person to confirm it's them, then saves the connection once more", async () => {
    const posts = stubCredentials([json(STEP_UP_BODY, 403), json(CREATED, 201)])
    const onCreated = await saveConnection()

    await waitFor(() => expect(onCreated).toHaveBeenCalledWith('acme-gh'))
    expect(posts).toHaveLength(2)
    expect(posts[1]).toEqual(posts[0])
    expect(clerk.prompts).toBe(1)
  })

  it('a closed prompt saves nothing and says so', async () => {
    clerk.answer = 'close'
    const posts = stubCredentials([json(STEP_UP_BODY, 403)])
    const onCreated = await saveConnection()
    const { STEP_UP_CANCELLED_MESSAGE } = await import('@/lib/theme-host/api')

    expect((await screen.findByRole('alert')).textContent).toBe(STEP_UP_CANCELLED_MESSAGE)
    expect(posts).toHaveLength(1)
    expect(onCreated).not.toHaveBeenCalled()
  })
})

describe("Tools → a telemetry datasource's inline credential under step-up (saas)", () => {
  it("a step-up 403 asks the person to confirm it's them, then creates it once more", async () => {
    const posts = stubCredentials([json(STEP_UP_BODY, 403), json(CREATED, 201)])
    const onCreated = await saveInlineCredential()

    await waitFor(() => expect(onCreated).toHaveBeenCalledWith(expect.objectContaining({ id: 99 })))
    expect(posts).toHaveLength(2)
    expect(posts[0]).toEqual(expect.objectContaining({ credential_type_id: 5, credential_data: { token: 'tok' } }))
    expect(clerk.prompts).toBe(1)
  })

  it('a refusal after the one retry says the confirmation failed', async () => {
    const posts = stubCredentials([json(STEP_UP_BODY, 403)])
    const onCreated = await saveInlineCredential()
    const { STEP_UP_FAILED_MESSAGE } = await import('@/lib/theme-host/api')

    expect((await screen.findByRole('alert')).textContent).toBe(STEP_UP_FAILED_MESSAGE)
    expect(posts).toHaveLength(2)
    expect(onCreated).not.toHaveBeenCalled()
  })
})
