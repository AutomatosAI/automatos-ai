/**
 * PRD-293 §4.1 — the person Settings judges its address on, in the enterprise edition, where whether this install
 * syncs with Automatos Cloud is the operator's own setting, read from `GET /api/hosted-services`:
 *
 * - an operator who manages the open workspace (the only person the Cloud sync section can be for) is not known
 *   until that answer is in, so `/settings/cloud-sync` is never judged on "unknown";
 * - a failed read ends the wait, with Cloud sync off;
 * - anyone else is known at once: the answer does not change what they have.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({
  role: 'owner',
  isAdmin: true,
  get: vi.fn(),
}))

vi.mock('@/lib/edition-name', () => ({ isEnterprise: true, resolveEdition: () => 'enterprise' }))
vi.mock('@/lib/auth-edition', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/auth-edition')>()),
  authEdition: 'enterprise',
  isSaaS: false,
  isLocal: false,
  isEnterprise: true,
}))
vi.mock('@/lib/api-client', () => ({ apiClient: { get: world.get } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', role: world.role }, isLoading: false }),
}))
vi.mock('@/contexts/role-context', () => ({
  useSystemRole: () => ({ isAdmin: world.isAdmin, isLoading: false }),
}))
vi.mock('@/hooks/use-cloud-sync', () => ({
  useCloudSyncStatus: (enabled: boolean) => ({ data: enabled ? { enabled: true } : undefined, isInitialLoading: false }),
}))

import { useSettingsPerson } from '../use-settings-person'

const SYNCS = { themeRevocations: false, cloudSync: true, cloudItems: false }

function renderPerson() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return renderHook(() => useSettingsPerson(), { wrapper })
}

/** A read that answers only when told to. */
function heldAnswer(): (value: unknown) => void {
  let answer: (value: unknown) => void = () => {}
  world.get.mockImplementation(() => new Promise((resolve) => { answer = resolve }))
  return (value) => answer(value)
}

beforeEach(() => {
  world.role = 'owner'
  world.isAdmin = true
  world.get.mockReset()
})

describe('the person, on the enterprise edition', () => {
  it('an operator who manages the workspace is not known until the install says whether it syncs', async () => {
    const answer = heldAnswer()
    const { result } = renderPerson()

    expect(result.current).toBeNull()
    await waitFor(() => expect(world.get).toHaveBeenCalledWith('/api/hosted-services'))
    expect(result.current).toBeNull()

    answer(SYNCS)
    await waitFor(() => expect(result.current).not.toBeNull())
    expect(result.current?.hosted.cloudSyncOn).toBe(true)
    expect(result.current?.edition).toEqual({ isSaaS: false, isLocal: false, isEnterprise: true })
  })

  it('a read that fails ends the wait, with Cloud sync off', async () => {
    world.get.mockRejectedValue(new Error('offline'))
    const { result } = renderPerson()

    await waitFor(() => expect(result.current).not.toBeNull())
    expect(result.current?.hosted.cloudSyncOn).toBe(false)
  })

  it('a person the answer does not matter to is known at once', () => {
    heldAnswer()
    world.isAdmin = false
    const { result } = renderPerson()

    expect(result.current).toEqual(expect.objectContaining({ isOperator: false, hosted: { cloudSyncOn: false } }))
  })

  it('an operator who only reads the workspace is known at once', () => {
    heldAnswer()
    world.role = 'viewer'
    const { result } = renderPerson()

    expect(result.current).toEqual(expect.objectContaining({ isOperator: true, role: 'viewer' }))
  })
})
