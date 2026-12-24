/** The open room after a break in the event stream: what was posted meanwhile was never told, so the room asks for it. */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getRoom: vi.fn(), listRooms: vi.fn(), markRoomRead: vi.fn(), searchRooms: vi.fn(), getRoomMessages: vi.fn(), cancelRoomTurn: vi.fn(),
}))
vi.mock('@/lib/rooms/api', () => api)

import { STREAM_RESUMED_EVENT } from '../board-changes'
import { useOpenRoom } from '../use-open-room'

const ROOM_ID = 'room-1'
const message = (id: string, createdAt: string) =>
  ({ id, role: 'user', author: null, mentions: [], replyTo: null, parts: [{ type: 'text', text: id }], createdAt })
const BEFORE = message('m-1', '2026-12-24T10:00:00Z')
const DURING = message('m-2', '2026-12-24T10:05:00Z')
const page = (...messages: unknown[]) => ({ messages, hasMore: false, nextBefore: null })

function openRoom() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return renderHook(() => useOpenRoom(ROOM_ID), { wrapper })
}
const streamResumed = () => act(async () => {
  window.dispatchEvent(new Event(STREAM_RESUMED_EVENT))
})

beforeEach(() => {
  Object.values(api).forEach((call) => call.mockReset())
  api.getRoom.mockResolvedValue({ id: ROOM_ID, title: 'Launch', members: [] })
  api.listRooms.mockResolvedValue([])
  api.markRoomRead.mockResolvedValue({ roomId: ROOM_ID, lastReadAt: null })
  api.getRoomMessages.mockResolvedValue(page(BEFORE))
})

describe('the open room when the event stream is back', () => {
  it('shows what was posted during the break, reads the room again and marks it read', async () => {
    const { result } = openRoom()
    await waitFor(() => expect(result.current.messages.messages).toHaveLength(1))
    await waitFor(() => expect(api.markRoomRead).toHaveBeenCalledTimes(1))
    const roomReads = api.getRoom.mock.calls.length

    api.getRoomMessages.mockResolvedValue(page(BEFORE, DURING))
    await streamResumed()

    await waitFor(() => expect(result.current.messages.messages.map(({ id }) => id)).toEqual(['m-1', 'm-2']))
    await waitFor(() => expect(api.getRoom.mock.calls.length).toBeGreaterThan(roomReads))
    expect(api.markRoomRead).toHaveBeenCalledTimes(2)
  })

  it('asks nothing once the room is closed', async () => {
    const { result, unmount } = openRoom()
    await waitFor(() => expect(result.current.messages.messages).toHaveLength(1))
    unmount()
    const reads = api.getRoomMessages.mock.calls.length
    await streamResumed()
    expect(api.getRoomMessages).toHaveBeenCalledTimes(reads)
  })
})
