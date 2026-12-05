/**
 * PRD-293 §4.1, US-213 — the person Settings judges its address on, built from the server's edition read
 * (`GET /api/settings/edition`), never from the build's edition:
 *
 * - nobody is known until the edition read has answered;
 * - a failed edition read leaves the person unknown (the page shows its failed state, never a guess), and Retry
 *   reads again;
 * - an operator who manages the open workspace, on an edition that calls the Sync, is not known until the Sync's
 *   status is in; where the edition does not call the Sync, the status is never asked;
 * - anyone else is known once the edition is.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({
  role: 'owner',
  isAdmin: true,
  get: vi.fn(),
  syncAsked: vi.fn(),
  syncLoading: false,
}))

vi.mock('@/lib/api-client', () => ({ apiClient: { get: world.get } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', role: world.role }, isLoading: false }),
}))
vi.mock('@/contexts/role-context', () => ({
  useSystemRole: () => ({ isAdmin: world.isAdmin, isLoading: false }),
}))
vi.mock('@/hooks/use-cloud-sync', () => ({
  useCloudSyncStatus: (enabled: boolean) => {
    world.syncAsked(enabled)
    if (!enabled) return { data: undefined, isInitialLoading: false }
    return world.syncLoading ? { data: undefined, isInitialLoading: true } : { data: { enabled: true }, isInitialLoading: false }
  },
}))

import { useSettingsEdition } from '../use-settings-edition'
import { useSettingsPerson } from '../use-settings-person'

const EDITION_PATH = '/api/settings/edition'
const LOCAL_ANSWER = {
  edition: 'local', sign_in: 'none', billing: false, session_mode: true, cloud_sync: true,
  profile_editable: true, multi_person: false, developer: false,
}
const HOSTED_ANSWER = {
  edition: 'saas', sign_in: 'clerk', billing: true, session_mode: false, cloud_sync: false,
  profile_editable: false, multi_person: true, developer: true,
}

function renderPerson() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
    logger: { log: () => {}, warn: () => {}, error: () => {} },
  })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return renderHook(() => ({ person: useSettingsPerson(), edition: useSettingsEdition() }), { wrapper })
}

/** The edition read, answered only when told to. */
function heldAnswer(): (value: unknown) => void {
  let answer: (value: unknown) => void = () => {}
  world.get.mockImplementation(() => new Promise((resolve) => { answer = resolve }))
  return (value) => answer(value)
}

beforeEach(() => {
  world.role = 'owner'
  world.isAdmin = true
  world.syncLoading = false
  world.get.mockReset()
  world.syncAsked.mockReset()
})

describe('the person, from the server’s edition read', () => {
  it('is not known until the edition read answers, then carries what the edition offers', async () => {
    const answer = heldAnswer()
    const { result } = renderPerson()

    await waitFor(() => expect(world.get).toHaveBeenCalledWith(EDITION_PATH))
    expect(result.current.person).toBeNull()

    answer(LOCAL_ANSWER)
    await waitFor(() => expect(result.current.person).not.toBeNull())
    expect(result.current.person?.edition).toEqual(expect.objectContaining({
      billing: false, sessionMode: true, cloudSync: true, developer: false, multiPerson: false, profileEditable: true,
    }))
    expect(result.current.person?.hosted.cloudSyncOn).toBe(true)
  })

  it('stays unknown when the edition read fails, says it failed, and Retry reads again', async () => {
    world.get.mockRejectedValue(new Error('offline'))
    const { result } = renderPerson()

    await waitFor(() => expect(result.current.edition.failed).toBe(true))
    expect(result.current.person).toBeNull()

    world.get.mockResolvedValue(HOSTED_ANSWER)
    act(() => result.current.edition.retry())
    await waitFor(() => expect(result.current.person).not.toBeNull())
    expect(result.current.edition.failed).toBe(false)
    expect(result.current.person?.edition).toEqual(expect.objectContaining({ billing: true, developer: true }))
  })

  it('an operator who manages the workspace waits for the Sync status where the edition calls the Sync', async () => {
    world.syncLoading = true
    world.get.mockResolvedValue(LOCAL_ANSWER)
    const { result, rerender } = renderPerson()

    await waitFor(() => expect(world.syncAsked).toHaveBeenCalledWith(true))
    expect(result.current.person).toBeNull()

    world.syncLoading = false
    rerender()
    await waitFor(() => expect(result.current.person?.hosted.cloudSyncOn).toBe(true))
  })

  it('never asks the Sync status where the edition does not call the Sync', async () => {
    world.get.mockResolvedValue(HOSTED_ANSWER)
    const { result } = renderPerson()

    await waitFor(() => expect(result.current.person).not.toBeNull())
    expect(world.syncAsked).not.toHaveBeenCalledWith(true)
    expect(result.current.person?.hosted.cloudSyncOn).toBe(false)
  })

  it.each([
    ['a person who is not the operator', 'owner', false],
    ['an operator who only reads the workspace', 'viewer', true],
  ])('%s is known once the edition is, without the Sync status', async (_who, role, isAdmin) => {
    world.role = role
    world.isAdmin = isAdmin
    world.syncLoading = true
    world.get.mockResolvedValue(LOCAL_ANSWER)
    const { result } = renderPerson()

    await waitFor(() => expect(result.current.person).toEqual(expect.objectContaining({ isOperator: isAdmin, role })))
    expect(result.current.person?.hosted.cloudSyncOn).toBe(false)
  })
})
