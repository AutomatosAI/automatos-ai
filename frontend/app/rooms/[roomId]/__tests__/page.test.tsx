/**
 * PRD-312 Track B (US-312-05) — `/rooms/<uuid>` permalink redirect: validates workspace.rooms and canonical RFC-4122
 * UUID syntax, redirecting valid links to `/rooms?room=<uuid>` and rendering not-found otherwise.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen, waitFor } from '@testing-library/react'
import React from 'react'

const state = vi.hoisted(() => ({
  workspace: null as unknown,
  isLoading: false,
  error: null as Error | null,
  params: {} as Record<string, string | string[]>,
}))
const notFound = vi.hoisted(() => vi.fn(() => {
  throw new Error('NEXT_NOT_FOUND')
}))
const replace = vi.hoisted(() => vi.fn())

vi.mock('next/navigation', () => ({
  notFound,
  useParams: () => state.params,
  useRouter: () => ({ replace }),
}))
vi.mock('@/components/layout/main-layout', () => ({ MainLayout: ({ children }: { children: React.ReactNode }) => <main>{children}</main> }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: state.workspace, isLoading: state.isLoading, error: state.error, refreshWorkspace: vi.fn() }),
}))

import RoomPermalinkPage from '../page'

const VALID_UUID = '550e8400-e29b-41d4-a716-446655440000'

afterEach(() => {
  cleanup()
  notFound.mockClear()
  replace.mockClear()
  Object.assign(state, { workspace: null, isLoading: false, error: null, params: {} })
})

describe('/rooms/[roomId] permalink redirect', () => {
  it('redirects a canonical RFC-4122 UUID to /rooms?room=<uuid> when Rooms is enabled', async () => {
    state.workspace = { id: 'w1', role: 'editor', rooms: true }
    state.params = { roomId: VALID_UUID }
    render(<RoomPermalinkPage />)
    await waitFor(() => expect(replace).toHaveBeenCalledWith(`/rooms?room=${VALID_UUID}`))
    expect(notFound).not.toHaveBeenCalled()
  })

  it('calls notFound() for malformed room IDs', () => {
    state.workspace = { id: 'w1', role: 'editor', rooms: true }
    state.params = { roomId: 'not-a-uuid' }
    expect(() => render(<RoomPermalinkPage />)).toThrow('NEXT_NOT_FOUND')
    expect(notFound).toHaveBeenCalled()
    expect(replace).not.toHaveBeenCalled()
  })

  it('calls notFound() when Rooms is disabled for the workspace', () => {
    state.workspace = { id: 'w1', role: 'owner', rooms: false }
    state.params = { roomId: VALID_UUID }
    expect(() => render(<RoomPermalinkPage />)).toThrow('NEXT_NOT_FOUND')
    expect(notFound).toHaveBeenCalled()
    expect(replace).not.toHaveBeenCalled()
  })

  it('waits while the workspace loads and shows an error state when workspace loading fails', () => {
    state.isLoading = true
    state.params = { roomId: VALID_UUID }
    render(<RoomPermalinkPage />)
    expect(screen.getByRole('status', { name: 'Loading the rooms' })).toBeTruthy()
    expect(replace).not.toHaveBeenCalled()

    cleanup()
    state.isLoading = false
    state.error = new Error('boom')
    render(<RoomPermalinkPage />)
    expect(screen.getByRole('alert')).toBeTruthy()
    expect(replace).not.toHaveBeenCalled()
  })
})
