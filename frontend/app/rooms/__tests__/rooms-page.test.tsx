/**
 * PRD-289 Wave 1 (US-108) — /rooms is there only while the install has rooms on (`GET /api/workspaces/current` →
 * `rooms`); opened while they are off, it is the app's normal not-found. While the workspace loads it waits, and a
 * workspace that failed to load says so.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import React from 'react'

const state = vi.hoisted(() => ({ workspace: null as unknown, isLoading: false, error: null as Error | null }))
const notFound = vi.hoisted(() => vi.fn(() => {
  throw new Error('NEXT_NOT_FOUND')
}))

vi.mock('next/navigation', () => ({ notFound }))
vi.mock('@/components/layout/main-layout', () => ({ MainLayout: ({ children }: { children: React.ReactNode }) => <main>{children}</main> }))
vi.mock('@/components/rooms/rooms-screen', () => ({ RoomsScreen: () => <p>the rooms</p> }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: state.workspace, isLoading: state.isLoading, error: state.error, refreshWorkspace: vi.fn() }),
}))

import RoomsPage from '../page'

afterEach(() => {
  cleanup()
  notFound.mockClear()
  Object.assign(state, { workspace: null, isLoading: false, error: null })
})

describe('the Rooms page', () => {
  it('shows the rooms while rooms are on', () => {
    state.workspace = { id: 'w1', role: 'editor', rooms: true }
    render(<RoomsPage />)
    expect(screen.getByText('the rooms')).toBeTruthy()
    expect(notFound).not.toHaveBeenCalled()
  })

  it('is the normal not-found while rooms are off', () => {
    state.workspace = { id: 'w1', role: 'owner', rooms: false }
    expect(() => render(<RoomsPage />)).toThrow('NEXT_NOT_FOUND')
    expect(notFound).toHaveBeenCalled()
  })

  it('waits while the workspace loads, and says when it failed', () => {
    state.isLoading = true
    render(<RoomsPage />)
    expect(screen.getByRole('status', { name: 'Loading the rooms' })).toBeTruthy()
    cleanup()
    state.isLoading = false
    state.error = new Error('boom')
    render(<RoomsPage />)
    expect(screen.getByRole('alert')).toBeTruthy()
    expect(screen.queryByText('the rooms')).toBeNull()
  })
})
