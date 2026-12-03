/**
 * PRD-290 §5.4 (US-201) — the make-a-room dialog offers core's kinds and those of the modules on in the workspace
 * (`GET /api/rooms/kinds`), says who joins with a module's kind, makes the room of the kind picked, and tells the
 * person which of the kind's agents were left out, and why.
 *
 * The <Select> is mocked as a native <select> (Radix's listbox needs pointer capture and scrollIntoView, which
 * jsdom does not implement).
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import React from 'react'

type MockSelectProps = { value: string; onValueChange: (value: string) => void; children: React.ReactNode }
type MockWrapperProps = { children: React.ReactNode }
type MockSelectItemProps = { value: string; children: React.ReactNode }

const toastWarning = vi.hoisted(() => vi.fn())
const createRoom = vi.hoisted(() => vi.fn())
const kindsAnswer = vi.hoisted(() => ({ data: undefined as unknown }))
vi.mock('sonner', () => ({ toast: { warning: toastWarning, error: vi.fn() } }))
vi.mock('@/lib/rooms/api', () => ({ createRoom }))
vi.mock('@/hooks/use-room-kinds', () => ({ useRoomKinds: () => kindsAnswer }))
vi.mock('@/hooks/use-room-candidates', () => ({
  CANDIDATES_FAILED: 'x',
  useRoomCandidates: () => ({ people: [], agents: [], loading: false, error: null }),
}))
vi.mock('@/components/ui/select', () => ({
  Select: ({ value, onValueChange, children }: MockSelectProps) => (
    <select data-testid="room-kind-select" value={value} onChange={(e) => onValueChange(e.target.value)}>
      {children}
    </select>
  ),
  SelectTrigger: ({ children }: MockWrapperProps) => <>{children}</>,
  SelectValue: () => null,
  SelectContent: ({ children }: MockWrapperProps) => <>{children}</>,
  SelectItem: ({ value, children }: MockSelectItemProps) => <option value={value}>{children}</option>,
}))

import { CreateRoomDialog } from '../create-room-dialog'

const MODULE_KINDS = [
  { name: 'channel', label: 'Channel', module: null, auto: false, agents: 0 },
  { name: 'standup', label: 'Stand-up', module: null, auto: false, agents: 0 },
  { name: 'acme.crew/review', label: 'Review', module: 'acme.crew', auto: true, agents: 2 },
]

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  kindsAnswer.data = undefined
})

function show(onCreated = vi.fn()) {
  render(
    <CreateRoomDialog open onOpenChange={vi.fn()} workspaceId="w1" people={false} agents={false} me={5} onCreated={onCreated} />,
  )
  return onCreated
}

const kindSelect = () => screen.getByTestId('room-kind-select') as HTMLSelectElement
const offered = () => within(kindSelect()).getAllByRole('option').map((option) => option.textContent)

describe('CreateRoomDialog kinds (PRD-290 US-201)', () => {
  it('offers core kinds until the server answers', () => {
    show()
    expect(offered()).toEqual(['Channel', 'Stand-up'])
  })

  it('offers the kinds of the modules that are on, and says who joins', () => {
    kindsAnswer.data = MODULE_KINDS
    show()
    expect(offered()).toEqual(['Channel', 'Stand-up', 'Review'])
    fireEvent.change(kindSelect(), { target: { value: 'acme.crew/review' } })
    expect(screen.getByText('From the module acme.crew: 2 of its agents and Auto join the room.')).toBeTruthy()
  })

  it('makes the room of the module kind picked and names the agents left out', async () => {
    kindsAnswer.data = MODULE_KINDS
    const room = { id: 'r1', roomKind: 'acme.crew/review', leftOut: [{ name: 'Mate', reason: 'Mate is paused.' }] }
    createRoom.mockResolvedValue(room)
    const onCreated = show()
    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Night review' } })
    fireEvent.change(kindSelect(), { target: { value: 'acme.crew/review' } })
    fireEvent.click(screen.getByRole('button', { name: 'Make the room' }))
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith(room))
    expect(createRoom).toHaveBeenCalledWith({ title: 'Night review', roomKind: 'acme.crew/review', members: [] })
    expect(toastWarning).toHaveBeenCalledWith('Not added: Mate (Mate is paused.)')
  })

  it('says nothing more when every agent of the kind joined', async () => {
    kindsAnswer.data = MODULE_KINDS
    createRoom.mockResolvedValue({ id: 'r2', roomKind: 'channel', leftOut: [] })
    const onCreated = show()
    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Plain' } })
    fireEvent.click(screen.getByRole('button', { name: 'Make the room' }))
    await waitFor(() => expect(onCreated).toHaveBeenCalled())
    expect(toastWarning).not.toHaveBeenCalled()
  })
})
