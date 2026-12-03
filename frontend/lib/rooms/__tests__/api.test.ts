/**
 * PRD-289 Wave 2 (D14) — one agent's asks are read through apiClient at `GET /api/rooms/asks?agent_id=`, with the
 * cursor of an older page when one is given; the answer is handed back as it came.
 * PRD-290 (§4.3) — the rooms one agent is a member of are read at `GET /api/rooms?agent_id=`; the body's `rooms`, or
 * an empty list when it has none.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

const get = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { get } }))

import { AGENT_ASKS_PATH, listAgentAsks, listAgentRooms } from '../api'
import type { AgentAsksPage, RoomSummary } from '../types'

const PAGE: AgentAsksPage = {
  asks: [{
    id: 'a1',
    direction: 'sent',
    other: { type: 'agent', id: 4, name: 'Ada' },
    room: { id: 'r1', title: 'Launch' },
    state: 'answered',
    createdAt: '2026-12-03T10:00:00+00:00',
    answeredAt: '2026-12-03T10:01:00+00:00',
  }],
  hasMore: true,
  nextBefore: 'a1',
}

afterEach(() => get.mockReset())

describe('listAgentAsks', () => {
  it('asks for one agent’s asks', async () => {
    get.mockResolvedValue(PAGE)
    await expect(listAgentAsks(7)).resolves.toEqual(PAGE)
    expect(AGENT_ASKS_PATH).toBe('/api/rooms/asks')
    expect(get).toHaveBeenCalledWith('/api/rooms/asks?agent_id=7')
  })

  it('pages back from a cursor', async () => {
    get.mockResolvedValue({ asks: [], hasMore: false, nextBefore: null })
    await listAgentAsks(7, 'a 1/2')
    expect(get).toHaveBeenCalledWith('/api/rooms/asks?agent_id=7&before=a%201%2F2')
  })
})

const ROOM: RoomSummary = {
  id: 'r1',
  title: 'Launch',
  roomKind: 'channel',
  createdAt: '2026-12-03T10:00:00+00:00',
  updatedAt: '2026-12-03T10:05:00+00:00',
  myRole: 'member',
  memberCount: 3,
  peopleCount: 1,
  agentCount: 2,
  lastMessage: null,
}

describe('listAgentRooms', () => {
  it('asks for the rooms one agent is a member of and hands back the list', async () => {
    get.mockResolvedValue({ rooms: [ROOM] })
    await expect(listAgentRooms(7)).resolves.toEqual([ROOM])
    expect(get).toHaveBeenCalledWith('/api/rooms?agent_id=7')
  })

  it('answers an empty list when the body has no rooms', async () => {
    get.mockResolvedValue({})
    await expect(listAgentRooms(7)).resolves.toEqual([])
    get.mockResolvedValue(undefined)
    await expect(listAgentRooms(7)).resolves.toEqual([])
  })
})
