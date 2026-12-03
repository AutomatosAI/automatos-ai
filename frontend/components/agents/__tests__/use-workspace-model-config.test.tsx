/**
 * PRD-287 §4.5 item 3 — the create-agent screen starts on the workspace's default: the model Auto runs on in
 * that workspace. With the read failing it starts on the install's default as before, and a model the person
 * picked is kept.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), put: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import { useWorkspaceModelConfig } from '../use-workspace-model-config'

const INSTALL = { provider: 'anthropic', model_id: 'claude-haiku' }
const AUTO = { provider: 'openrouter', model_id: 'vendor/auto-model' }

function answer(autoRead: () => Promise<unknown>) {
  api.get.mockImplementation((path: string) => {
    if (path === '/api/workspaces/current/orchestrator') return autoRead()
    if (path === '/api/models/platform-default') return Promise.resolve(INSTALL)
    return Promise.reject(new Error(`unexpected ${path}`))
  })
}

function renderConfig() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return renderHook(() => useWorkspaceModelConfig(), { wrapper })
}

beforeEach(() => {
  api.get.mockReset()
})

afterEach(cleanup)

describe('a new agent’s model', () => {
  it('starts on the model Auto runs on in this workspace', async () => {
    answer(() => Promise.resolve({ llm: { ...AUTO, follows_install_default: false } }))
    const { result } = renderConfig()

    await waitFor(() => expect(result.current[0].model_id).toBe(AUTO.model_id))
    expect(result.current[0].provider).toBe(AUTO.provider)
  })

  it('starts on the install’s default when Auto still follows it', async () => {
    answer(() => Promise.resolve({ llm: { ...INSTALL, follows_install_default: true } }))
    const { result } = renderConfig()

    await waitFor(() => expect(result.current[0].model_id).toBe(INSTALL.model_id))
    expect(result.current[0].provider).toBe(INSTALL.provider)
  })

  it('keeps what it starts on when the read fails', async () => {
    answer(() => Promise.reject(new Error('down')))
    const { result } = renderConfig()
    const before = result.current[0]

    await waitFor(() => expect(api.get).toHaveBeenCalledWith('/api/workspaces/current/orchestrator'))
    expect(result.current[0]).toEqual(before)
  })

  it('does not replace a model the person picked before the read landed', async () => {
    let land: (value: unknown) => void = () => undefined
    answer(() => new Promise((resolve) => { land = resolve }))
    const { result } = renderConfig()

    act(() => result.current[1]((prev) => ({ ...prev, provider: 'nvidia', model_id: 'picked-model' })))
    await act(async () => land({ llm: AUTO }))

    expect(result.current[0].model_id).toBe('picked-model')
    expect(result.current[0].provider).toBe('nvidia')
  })

  it('starts the next agent on the workspace’s default again after a reset', async () => {
    answer(() => Promise.resolve({ llm: AUTO }))
    const { result } = renderConfig()
    await waitFor(() => expect(result.current[0].model_id).toBe(AUTO.model_id))

    act(() => result.current[1]((prev) => ({ ...prev, model_id: 'picked-model' })))
    act(() => result.current[2]())

    expect(result.current[0].model_id).toBe(AUTO.model_id)
  })
})
