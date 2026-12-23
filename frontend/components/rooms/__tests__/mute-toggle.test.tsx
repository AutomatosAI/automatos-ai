/**
 * PRD-289 Wave 4 (US-402, D12) — muting a room: a member's switch beside Members mutes and unmutes the room for them
 * (through lib/rooms/api.ts), writes the answer into the room it holds, and shows a refusal's sentence; a manager who
 * is not in the room has no switch. In the list, a muted room carries a crossed bell named "Muted".
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import React from 'react'
import { roomAbilities } from '@/lib/rooms/permissions'
import type { Room, RoomSummary } from '@/lib/rooms/types'

const toastError = vi.hoisted(() => vi.fn())
const muteRoom = vi.hoisted(() => vi.fn())
const unmuteRoom = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: { error: toastError } }))
vi.mock('@/lib/rooms/api', () => ({
  muteRoom,
  unmuteRoom,
  deleteRoom: vi.fn(),
  leaveRoom: vi.fn(),
  renameRoom: vi.fn(),
  removeRoomMember: vi.fn(),
  addRoomMember: vi.fn(),
}))
vi.mock('@/hooks/use-room-candidates', () => ({
  CANDIDATES_FAILED: 'x',
  useRoomCandidates: () => ({ people: [], agents: [], loading: false, error: null }),
}))

import { MUTE_LABEL, MUTED_HINT, MuteToggle, UNMUTED_HINT } from '../mute-toggle'
import { MUTED_MARK, RoomListItem } from '../room-list-item'
import { RoomHeader } from '../room-header'

const ROOM: Room = {
  id: 'r1',
  title: 'Launch',
  roomKind: 'channel',
  createdAt: null,
  updatedAt: null,
  myRole: 'member',
  myMuted: false,
  memberCount: 2,
  peopleCount: 1,
  agentCount: 1,
  members: [
    { type: 'user', id: 5, name: 'Rita', role: 'member', addedAt: null },
    { type: 'agent', id: 7, name: 'Auto', role: 'member', addedAt: null },
  ],
}

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

function toggle(room: Room = ROOM) {
  const onChanged = vi.fn()
  render(<MuteToggle room={room} onChanged={onChanged} />)
  return { onChanged, button: screen.getByRole('button', { name: MUTE_LABEL }) }
}

describe('MuteToggle', () => {
  it('mutes an unmuted room and writes the answer into the room', async () => {
    muteRoom.mockResolvedValue({ muted: true })
    const { onChanged, button } = toggle()
    expect(button).toHaveAttribute('aria-pressed', 'false')
    expect(button).toHaveAttribute('title', UNMUTED_HINT)

    fireEvent.click(button)

    await waitFor(() => expect(onChanged).toHaveBeenCalledWith({ ...ROOM, myMuted: true }))
    expect(muteRoom).toHaveBeenCalledWith('r1')
    expect(unmuteRoom).not.toHaveBeenCalled()
  })

  it('unmutes a muted room', async () => {
    unmuteRoom.mockResolvedValue({ muted: false })
    const { onChanged, button } = toggle({ ...ROOM, myMuted: true })
    expect(button).toHaveAttribute('aria-pressed', 'true')
    expect(button).toHaveAttribute('title', MUTED_HINT)

    fireEvent.click(button)

    await waitFor(() => expect(onChanged).toHaveBeenCalledWith({ ...ROOM, myMuted: false }))
    expect(unmuteRoom).toHaveBeenCalledWith('r1')
    expect(muteRoom).not.toHaveBeenCalled()
  })

  it('treats a room read with no myMuted as unmuted', () => {
    const { button } = toggle({ ...ROOM, myMuted: undefined })
    expect(button).toHaveAttribute('aria-pressed', 'false')
  })

  it('shows the backend’s sentence when the room refuses, and changes nothing', async () => {
    muteRoom.mockRejectedValue(Object.assign(new Error('HTTP 404'), { status: 404, body: { detail: 'Room not found' } }))
    const { onChanged, button } = toggle()

    fireEvent.click(button)

    await waitFor(() => expect(toastError).toHaveBeenCalledWith('Room not found'))
    expect(onChanged).not.toHaveBeenCalled()
  })
})

describe('RoomHeader', () => {
  function header(room: Room, workspaceRole = 'editor') {
    const abilities = roomAbilities({ workspaceRole, myRole: room.myRole, onePerson: false })
    render(<RoomHeader room={room} abilities={abilities} me={5} workspaceId="w1" onChanged={vi.fn()} onGone={vi.fn()} />)
  }

  it('gives a member the mute switch beside Members', () => {
    header(ROOM)
    expect(screen.getByRole('button', { name: MUTE_LABEL })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Members' })).toBeTruthy()
  })

  it('gives a manager who is not in the room no mute switch', () => {
    header({ ...ROOM, myRole: null }, 'admin')
    expect(screen.queryByRole('button', { name: MUTE_LABEL })).toBeNull()
  })
})

describe('RoomListItem', () => {
  const summary: RoomSummary = {
    id: 'r1',
    title: 'Launch',
    roomKind: 'channel',
    createdAt: null,
    updatedAt: null,
    myRole: 'member',
    memberCount: 2,
    peopleCount: 1,
    agentCount: 1,
    lastMessage: null,
  }

  it('marks a muted room', () => {
    render(<ul><RoomListItem room={{ ...summary, myMuted: true }} active={false} unread={false} onOpen={vi.fn()} /></ul>)
    expect(screen.getByLabelText(MUTED_MARK)).toBeTruthy()
  })

  it('has no muted mark on a room that is not muted, or a read with no myMuted', () => {
    render(<ul><RoomListItem room={{ ...summary, myMuted: false }} active={false} unread={false} onOpen={vi.fn()} /></ul>)
    expect(screen.queryByLabelText(MUTED_MARK)).toBeNull()
    cleanup()
    render(<ul><RoomListItem room={summary} active={false} unread={false} onOpen={vi.fn()} /></ul>)
    expect(screen.queryByLabelText(MUTED_MARK)).toBeNull()
  })
})
