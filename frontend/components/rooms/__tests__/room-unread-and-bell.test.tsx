/**
 * Issue #1806 — frontend integration checks:
 * 1. Opening a room via useOpenRoom calls POST /api/rooms/{id}/read and zeros cached unreadCount.
 * 2. Clicking a room mention notification in NotificationBell marks it read and navigates to /rooms?room=<id>.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'
import type { Room, RoomSummary } from '@/lib/rooms/types'
import type { NotificationPages } from '@/hooks/use-notifications-api'

const push = vi.hoisted(() => vi.fn())
const markReadNotification = vi.hoisted(() => vi.fn())
const getRoomMock = vi.hoisted(() => vi.fn())
const markRoomReadMock = vi.hoisted(() => vi.fn())
const listRoomsMock = vi.hoisted(() => vi.fn())
const getRoomMessagesMock = vi.hoisted(() => vi.fn())

vi.mock('next/navigation', () => ({ useRouter: () => ({ push }) }))
vi.mock('@/hooks/use-notifications-api', () => ({
  useUnreadNotificationCount: () => ({ data: { count: 1 } }),
  useNotificationPages: () => ({
    rows: [
      {
        id: 'n-room-1',
        workspace_id: 'ws-1',
        user_id: 2,
        event_type: 'room_mention',
        title: 'Ed mentioned you in Launch',
        message: 'Please review the release checklist',
        link_type: 'room',
        link_id: 'room-42',
        agent_id: null,
        agent_name: null,
        status: 'ok',
        read_at: null,
        dismissed_at: null,
        created_at: new Date().toISOString(),
      },
    ],
    total: 1,
    loading: false,
    failed: false,
    hasMore: false,
    loadingMore: false,
    moreFailed: false,
    showMore: vi.fn(),
    retry: vi.fn(),
  } satisfies NotificationPages),
  useMarkNotificationRead: () => ({ mutate: markReadNotification }),
  useMarkAllNotificationsRead: () => ({ mutate: vi.fn(), isLoading: false }),
  useDismissNotification: () => ({ mutate: vi.fn() }),
}))
vi.mock('@/lib/rooms/api', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/rooms/api')>()),
  getRoom: getRoomMock,
  listRooms: listRoomsMock,
  markRoomRead: markRoomReadMock,
  getRoomMessages: getRoomMessagesMock,
}))

import { NotificationBell } from '@/components/notifications/notification-bell'
import { useOpenRoom } from '@/hooks/use-open-room'
import { roomsQueryKeys } from '@/hooks/use-rooms'

const SAMPLE_ROOM: Room = {
  id: 'room-42',
  title: 'Launch',
  roomKind: 'channel',
  createdAt: null,
  updatedAt: null,
  myRole: 'member',
  memberCount: 2,
  peopleCount: 2,
  agentCount: 0,
  members: [],
}

const SAMPLE_SUMMARY: RoomSummary = {
  id: 'room-42',
  title: 'Launch',
  roomKind: 'channel',
  createdAt: null,
  updatedAt: null,
  myRole: 'member',
  memberCount: 2,
  peopleCount: 2,
  agentCount: 0,
  lastMessage: null,
  unreadCount: 4,
}

function OpenRoomHarness({ roomId }: { readonly roomId: string }) {
  const { detail } = useOpenRoom(roomId)
  return <div>{detail.data?.title ?? 'loading'}</div>
}

afterEach(() => {
  cleanup()
  push.mockReset()
  markReadNotification.mockReset()
  getRoomMock.mockReset()
  markRoomReadMock.mockReset()
  listRoomsMock.mockReset()
  getRoomMessagesMock.mockReset()
})

describe('useOpenRoom read watermark (Issue #1806)', () => {
  it('calls markRoomRead once the room loads and zeroes its cached unreadCount', async () => {
    getRoomMock.mockResolvedValue(SAMPLE_ROOM)
    getRoomMessagesMock.mockResolvedValue({ messages: [], hasMore: false, nextBefore: null })
    markRoomReadMock.mockResolvedValue({ roomId: 'room-42', lastReadAt: '2026-12-10T15:00:00+00:00' })
    listRoomsMock.mockResolvedValue([{ ...SAMPLE_SUMMARY, unreadCount: 0 }])

    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    queryClient.setQueryData<readonly RoomSummary[]>(roomsQueryKeys.list, [SAMPLE_SUMMARY])

    render(
      <QueryClientProvider client={queryClient}>
        <OpenRoomHarness roomId="room-42" />
      </QueryClientProvider>,
    )

    await waitFor(() => expect(markRoomReadMock).toHaveBeenCalledWith('room-42'))
    expect(markRoomReadMock).toHaveBeenCalledTimes(1)
    const cached = queryClient.getQueryData<readonly RoomSummary[]>(roomsQueryKeys.list)
    expect(cached?.[0]?.unreadCount).toBe(0)
  })
})

describe('NotificationBell room mention (Issue #1806)', () => {
  it('renders a room mention notification and navigates to /rooms?room=<id> on click', () => {
    render(<NotificationBell />)
    fireEvent.click(screen.getByRole('button', { name: /Notifications/i }))

    const row = screen.getByText('Ed mentioned you in Launch')
    expect(row).toBeTruthy()
    expect(screen.getByText('Please review the release checklist')).toBeTruthy()

    fireEvent.click(row)
    expect(markReadNotification).toHaveBeenCalledWith('n-room-1')
    expect(push).toHaveBeenCalledWith('/rooms?room=room-42')
  })
})
