/**
 * PRD-289 Wave 1 (US-108, D10) — the members dialog: each member with their room role; the room's owner may remove
 * others (never themselves: that is Leave) and add; a member may only leave. On the one-person edition no person is
 * offered to add, only agents. A refusal shows the backend's sentence.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import React from 'react'
import { roomAbilities } from '@/lib/rooms/permissions'
import type { Room } from '@/lib/rooms/types'

const toastError = vi.hoisted(() => vi.fn())
const removeRoomMember = vi.hoisted(() => vi.fn())
const candidatesAsked = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: { error: toastError } }))
vi.mock('@/lib/rooms/api', () => ({ removeRoomMember, addRoomMember: vi.fn() }))
vi.mock('@/hooks/use-room-candidates', () => ({
  CANDIDATES_FAILED: 'x',
  useRoomCandidates: (needs: { people: boolean; agents: boolean }) => {
    candidatesAsked(needs)
    return {
      people: needs.people ? [{ type: 'user', id: 9, name: 'Sam' }] : [],
      agents: needs.agents ? [{ type: 'agent', id: 8, name: 'Scout' }] : [],
      loading: false,
      error: null,
    }
  },
}))

import { MembersDialog } from '../members-dialog'

const ROOM: Room = {
  id: 'r1',
  title: 'Launch',
  roomKind: 'channel',
  createdAt: null,
  updatedAt: null,
  myRole: 'owner',
  memberCount: 3,
  peopleCount: 2,
  agentCount: 1,
  members: [
    { type: 'user', id: 5, name: 'Rita', role: 'owner', addedAt: null },
    { type: 'user', id: 6, name: 'Tom', role: 'viewer', addedAt: null },
    { type: 'agent', id: 7, name: 'Auto', role: 'member', addedAt: null },
  ],
}

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

function show(myRole: string, onePerson: boolean, room: Room = ROOM) {
  const abilities = roomAbilities({ workspaceRole: 'editor', myRole, onePerson })
  render(
    <MembersDialog open onOpenChange={vi.fn()} room={room} abilities={abilities} me={5} workspaceId="w1" onChanged={vi.fn()} onLeave={vi.fn()} />,
  )
}

describe('MembersDialog', () => {
  it('lists each member with their room role', () => {
    show('member', false)
    expect(screen.getByText('Rita (you)')).toBeTruthy()
    expect(screen.getByText('Owner')).toBeTruthy()
    expect(screen.getByText('Viewer')).toBeTruthy()
    expect(screen.getByText('Agent')).toBeTruthy()
  })

  it('lets a member leave, and not remove or add', () => {
    show('member', false)
    expect(screen.getByRole('button', { name: /Leave the room/ })).toBeTruthy()
    expect(screen.queryByRole('button', { name: /^Remove / })).toBeNull()
    expect(screen.queryByLabelText('Add someone')).toBeNull()
  })

  it('lets the owner remove others but not themselves, and add', () => {
    show('owner', false)
    expect(screen.getByRole('button', { name: 'Remove Tom' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Remove Auto' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Remove Rita' })).toBeNull()
    expect(screen.getByLabelText('Add someone')).toBeTruthy()
    expect(candidatesAsked).toHaveBeenLastCalledWith(expect.objectContaining({ people: true, agents: true }))
  })

  it('never offers a person on the one-person edition', () => {
    show('owner', true)
    expect(candidatesAsked).toHaveBeenLastCalledWith(expect.objectContaining({ people: false, agents: true }))
  })

  it('shows the backend’s sentence when a removal is refused', async () => {
    removeRoomMember.mockRejectedValueOnce(Object.assign(new Error('HTTP 409'), { status: 409, body: { detail: 'A room keeps at least one owner.' } }))
    show('owner', false)
    fireEvent.click(screen.getByRole('button', { name: 'Remove Tom' }))
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('A room keeps at least one owner.'))
    expect(removeRoomMember).toHaveBeenCalledWith('r1', 'user', 6)
  })
})
