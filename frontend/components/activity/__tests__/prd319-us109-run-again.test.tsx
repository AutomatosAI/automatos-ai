/**
 * PRD-319 US-109: Run again goes through the server's rerun route, which keeps the run's inputs and follows the
 * workspace's approval rule. These run the real hook and apiClient against a fake backend.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ActivityFeedItem } from '@/hooks/use-activity-api'

const toasts = vi.hoisted(() => ({ shown: vi.fn(), success: vi.fn(), error: vi.fn() }))
const server = vi.hoisted(() => ({ status: 200, body: {} as unknown, calls: [] as string[] }))

vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock('sonner', () => ({ toast: Object.assign(toasts.shown, { success: toasts.success, error: toasts.error }) }))
vi.mock('@/components/command-center/use-can-act', () => ({ useCanAct: () => true }))

import { ExecutionDetail } from '../execution-detail'

const RUN: ActivityFeedItem = {
  id: 'recipe-exec-55', type: 'recipe', name: 'Weekly digest', status: 'completed', started_at: null,
  completed_at: null, duration_seconds: null, agent: null, agents: [], summary: '', source_id: '9', source_url: null,
  trigger: 'manual', error_message: null,
}

async function backend(url: string, init?: RequestInit): Promise<Response> {
  server.calls.push(`${init?.method ?? 'GET'} ${new URL(url, 'http://app.test').pathname}`)
  return new Response(JSON.stringify(server.body), { status: server.status,
    headers: { 'Content-Type': 'application/json' } })
}

function runAgain() {
  const client = new QueryClient({ defaultOptions: { mutations: { retry: false } } })
  render(<QueryClientProvider client={client}><ExecutionDetail item={RUN} /></QueryClientProvider>)
  fireEvent.click(screen.getByRole('button', { name: /Re-run/ }))
}

beforeEach(() => {
  Object.assign(server, { status: 200, calls: [], body: { status: 'started', recipe_execution_id: 'rerun-1' } })
  Object.values(toasts).forEach((toast) => toast.mockReset())
  vi.stubGlobal('fetch', vi.fn(backend))
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('Run again', () => {
  it('reruns that run, so it gets the same details', async () => {
    runAgain()

    await waitFor(() => expect(toasts.success).toHaveBeenCalledWith('Playbook execution started'))
    expect(server.calls).toEqual(['POST /api/workflow-recipes/9/executions/exec-55/rerun'])
  })

  it('says when the run waits for an approval', async () => {
    server.body = { status: 'awaiting_approval', recipe_execution_id: null, grant_id: 4 }
    runAgain()

    await waitFor(() => expect(toasts.shown).toHaveBeenCalledWith('Waiting for approval', {
      description: 'This run starts once it is approved. Find it in Needs you on the Command Center.',
    }))
    expect(toasts.success).not.toHaveBeenCalled()
  })

  it('says why when there are too many runs (429)', async () => {
    const words = '3 of 3 runs are going in this workspace, so this run was not started. Start it again when one finishes.'
    Object.assign(server, { status: 429, body: { detail: { error: 'concurrency_limit', detail: words } } })
    runAgain()

    await waitFor(() => expect(toasts.error).toHaveBeenCalledWith('The run did not start', { description: words }))
  })

  it("shows the server's words for any other refusal", async () => {
    const words = 'Playbook 9 "Weekly digest" can\'t run: step 1 has no agent.'
    Object.assign(server, { status: 400, body: { detail: words } })
    runAgain()

    await waitFor(() => expect(toasts.error).toHaveBeenCalledWith('The run did not start', { description: words }))
  })
})
