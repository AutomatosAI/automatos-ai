/** The Rooms page after a break in the event stream: the list is asked again, by the page or by the open room, not both. */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const nav = vi.hoisted(() => ({ search: '' }))
const listRooms = vi.hoisted(() => vi.fn())

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(nav.search),
}))
vi.mock('@/hooks/use-board-event-stream', () => ({ useBoardEventStream: vi.fn() }))
vi.mock('@/hooks/use-profile', () => ({ useProfile: () => ({ data: { id: 5 } }) }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { id: 'w1', role: 'viewer' } }) }))
vi.mock('@/lib/rooms/api', () => ({ listRooms }))
vi.mock('../create-room-dialog', () => ({ CreateRoomDialog: () => null }))
vi.mock('../room-view', () => ({ RoomView: () => <p>the open room</p> }))
vi.mock('../room-sidebar', async () => {
  const { useRoomList } = await import('@/hooks/use-rooms')
  function RoomSidebar() {
    const { data } = useRoomList()
    return <p>{data ? `${data.length} rooms` : 'loading'}</p>
  }
  return { RoomSidebar }
})

import { STREAM_RESUMED_EVENT } from '@/hooks/board-changes'
import { RoomsScreen } from '../rooms-screen'

async function showRooms() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={client}><RoomsScreen /></QueryClientProvider>)
  await screen.findByText('1 rooms')
}
const streamResumed = () => act(async () => {
  window.dispatchEvent(new Event(STREAM_RESUMED_EVENT))
})

beforeEach(() => {
  nav.search = ''
  listRooms.mockReset()
  listRooms.mockResolvedValueOnce([{ id: 'r1' }]).mockResolvedValue([{ id: 'r1' }, { id: 'r2' }])
})
afterEach(cleanup)

describe('the room list when the event stream is back', () => {
  it('is asked again while no room is open', async () => {
    await showRooms()
    await streamResumed()
    await waitFor(() => expect(screen.getByText('2 rooms')).toBeInTheDocument())
    expect(listRooms).toHaveBeenCalledTimes(2)
  })

  it('is left to the open room, which asks for it itself', async () => {
    nav.search = 'room=r1'
    await showRooms()
    expect(screen.getByText('the open room')).toBeInTheDocument()
    await streamResumed()
    expect(listRooms).toHaveBeenCalledTimes(1)
  })
})
