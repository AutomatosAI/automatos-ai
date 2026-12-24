/**
 * The current workspace's id comes from the one WorkspaceProvider: however many components ask for it, it is read once,
 * it follows a switch, and a page that has it never goes back to its loading state while the provider reads again.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render, renderHook, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const auth = vi.hoisted(() => ({ isLoaded: true, isSignedIn: true, getToken: async () => null }))
vi.mock('@/lib/auth-hooks', () => ({
  useAuth: () => auth,
  useOrganization: () => ({ organization: null }),
}))
vi.mock('next/navigation', () => ({ usePathname: () => '/deliverables' }))

import { WorkspaceProvider, useWorkspace as useProvidedWorkspace } from '@/components/workspace-provider'
import { useWorkspace } from '@/hooks/use-workspace'

const CURRENT = '/api/workspaces/current?ai_providers=false'
let fetchMock: ReturnType<typeof vi.fn>

/** Answers with the workspace the request names, or ws-1. */
async function currentWorkspace(_url: string, init?: RequestInit) {
  const id = (init?.headers as Record<string, string> | undefined)?.['X-Workspace-ID'] ?? 'ws-1'
  return { ok: true, status: 200, json: async () => ({ id, name: id, settings: {} }) }
}

const timesRead = () => fetchMock.mock.calls.filter(([url]) => String(url).endsWith(CURRENT)).length

function Providers({ children }: { children: ReactNode }) {
  return (
    <QueryClientProvider client={new QueryClient()}>
      <WorkspaceProvider>{children}</WorkspaceProvider>
    </QueryClientProvider>
  )
}

function Shown({ name }: { name: string }) {
  const { workspaceId, loading } = useWorkspace()
  return <p data-testid={name}>{loading ? 'loading' : workspaceId}</p>
}

const useBoth = () => ({ mine: useWorkspace(), provided: useProvidedWorkspace() })

beforeEach(() => {
  auth.isLoaded = true
  auth.isSignedIn = true
  window.localStorage.clear()
  fetchMock = vi.fn(currentWorkspace)
  vi.stubGlobal('fetch', fetchMock)
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('useWorkspace', () => {
  it('is read once for every component that asks', async () => {
    render(<Providers><Shown name="a" /><Shown name="b" /><Shown name="c" /></Providers>)
    for (const name of ['a', 'b', 'c']) await waitFor(() => expect(screen.getByTestId(name)).toHaveTextContent('ws-1'))
    expect(timesRead()).toBe(1)
  })

  it('follows a switch to another workspace', async () => {
    const { result } = renderHook(useBoth, { wrapper: Providers })
    await waitFor(() => expect(result.current.mine.workspaceId).toBe('ws-1'))
    await act(async () => { await result.current.provided.switchWorkspace?.('ws-2') })
    expect(result.current.mine).toEqual({ workspaceId: 'ws-2', loading: false, error: null })
  })

  it('is not loading again while the provider reads the workspace again', async () => {
    const { result } = renderHook(useBoth, { wrapper: Providers })
    await waitFor(() => expect(result.current.mine.workspaceId).toBe('ws-1'))
    fetchMock.mockImplementation(() => new Promise(() => undefined))
    act(() => { void result.current.provided.refreshWorkspace() })
    await waitFor(() => expect(result.current.provided.isLoading).toBe(true))
    expect(result.current.mine).toEqual({ workspaceId: 'ws-1', loading: false, error: null })
  })

  it('says so when the workspace could not be read', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    fetchMock.mockResolvedValue({ ok: false, status: 500, json: async () => ({}) })
    const { result } = renderHook(useWorkspace, { wrapper: Providers })
    await waitFor(() => expect(result.current.error).toBe('Failed to load workspace configuration'))
    expect(result.current).toMatchObject({ workspaceId: null, loading: false })
  })

  it('waits for the sign-in to be known, and a signed-out visitor has none', async () => {
    auth.isLoaded = false
    auth.isSignedIn = false
    const { result, rerender } = renderHook(useWorkspace, { wrapper: Providers })
    expect(result.current).toEqual({ workspaceId: null, loading: true, error: null })
    auth.isLoaded = true
    rerender()
    await waitFor(() => expect(result.current).toEqual({ workspaceId: null, loading: false, error: null }))
    expect(timesRead()).toBe(0)
  })
})
