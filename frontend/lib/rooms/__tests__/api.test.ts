/**
 * PRD-289 Wave 2 (D14) — one agent's asks are read through apiClient at `GET /api/rooms/asks?agent_id=`, with the
 * cursor of an older page when one is given; the answer is handed back as it came.
 * PRD-291 (§4.3) — the rooms one agent is a member of are read at `GET /api/rooms?agent_id=`; the body's `rooms`, or
 * an empty list when it has none.
 * PRD-291 US-307 — one agent's replies are read at `GET /api/rooms/replies?agent_id=`, with the cursor of an older page
 * when one is given; a body without `replies` is an empty last page.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

const get = vi.hoisted(() => vi.fn())
const post = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { get, post } }))

import {
  AGENT_ASKS_PATH,
  AGENT_REPLIES_PATH,
  listAgentAsks,
  listAgentReplies,
  listAgentRooms,
  markRoomRead,
  openRoomFromTicket,
  roomReadPath,
  ticketRoomPath,
  type AgentRepliesPage,
} from '../api'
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

afterEach(() => {
  get.mockReset()
  post.mockReset()
})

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

const REPLIES: AgentRepliesPage = {
  replies: [{ id: 'm1', room: { id: 'r1', title: 'Launch' }, createdAt: '2026-12-03T10:00:00+00:00', excerpt: 'Ten euros.' }],
  hasMore: true,
  nextBefore: 'm1',
}

describe('listAgentReplies', () => {
  it("asks for one agent's replies and hands the page back", async () => {
    get.mockResolvedValue(REPLIES)
    await expect(listAgentReplies(7)).resolves.toEqual(REPLIES)
    expect(AGENT_REPLIES_PATH).toBe('/api/rooms/replies')
    expect(get).toHaveBeenCalledWith('/api/rooms/replies?agent_id=7')
  })

  it('pages back from a cursor', async () => {
    get.mockResolvedValue({ replies: [], hasMore: false, nextBefore: null })
    await listAgentReplies(7, 'm 1/2')
    expect(get).toHaveBeenCalledWith('/api/rooms/replies?agent_id=7&before=m%201%2F2')
  })

  it('reads a body without replies as an empty last page', async () => {
    get.mockResolvedValue({})
    await expect(listAgentReplies(7)).resolves.toEqual({ replies: [], hasMore: false, nextBefore: null })
    get.mockResolvedValue(undefined)
    await expect(listAgentReplies(7)).resolves.toEqual({ replies: [], hasMore: false, nextBefore: null })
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

describe('openRoomFromTicket (PRD-297 US-501)', () => {
  it('posts to /api/v1/tasks/{id}/room with the chosen room kind', async () => {
    post.mockResolvedValue({ id: 'room-1', roomKind: 'acme.cases/triage' })
    expect(ticketRoomPath(42)).toBe('/api/v1/tasks/42/room')
    await openRoomFromTicket(42, { roomKind: 'acme.cases/triage' })
    expect(post).toHaveBeenCalledWith('/api/v1/tasks/42/room', { roomKind: 'acme.cases/triage' })
  })
})

describe('markRoomRead (Issue #1806)', () => {
  it('posts to /api/rooms/{id}/read', async () => {
    post.mockResolvedValue({ roomId: 'r1', lastReadAt: '2026-12-10T15:00:00+00:00' })
    expect(roomReadPath('r1')).toBe('/api/rooms/r1/read')
    await expect(markRoomRead('r1')).resolves.toEqual({ roomId: 'r1', lastReadAt: '2026-12-10T15:00:00+00:00' })
    expect(post).toHaveBeenCalledWith('/api/rooms/r1/read')
  })
})
