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

if (typeof globalThis.ResizeObserver === 'undefined') {
  globalThis.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

type MockSelectProps = { value: string; onValueChange: (value: string) => void; children: React.ReactNode }
type MockWrapperProps = { children: React.ReactNode }
type MockSelectItemProps = { value: string; children: React.ReactNode }

const toastWarning = vi.hoisted(() => vi.fn())
const createRoom = vi.hoisted(() => vi.fn())
const kindsAnswer = vi.hoisted(() => ({ data: undefined as unknown }))
const candidatesAnswer = vi.hoisted(() => ({
  people: [] as unknown[],
  agents: [] as unknown[],
  loading: false,
  error: null as unknown,
}))
vi.mock('sonner', () => ({ toast: { warning: toastWarning, error: vi.fn() } }))
vi.mock('@/lib/rooms/api', () => ({ createRoom }))
vi.mock('@/hooks/use-room-kinds', () => ({ useRoomKinds: () => kindsAnswer }))
vi.mock('@/hooks/use-room-candidates', () => ({
  CANDIDATES_FAILED: 'x',
  useRoomCandidates: () => candidatesAnswer,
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
  candidatesAnswer.people = []
  candidatesAnswer.agents = []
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

describe('CreateRoomDialog crew preview & per-room override (PRD-297 US-302)', () => {
  const KINDS_WITH_CREW = [
    { name: 'channel', label: 'Channel', module: null, auto: false, agents: 0 },
    {
      name: 'acme.crew/review',
      label: 'Review',
      module: 'acme.crew',
      auto: true,
      agents: 2,
      crew: [
        { id: 10, name: 'Watchkeeper', purpose: 'Monitors overnight logs', is_auto: false },
        { id: 11, name: 'Auto', purpose: 'Workspace orchestrator', is_auto: true },
      ],
      is_custom_crew: false,
      suggestion_changed: false,
    },
  ]

  it('shows the module kind crew with each agent purpose and lets the user remove and add agents for this room alone', async () => {
    kindsAnswer.data = KINDS_WITH_CREW
    candidatesAnswer.agents = [
      { type: 'agent', id: 10, name: 'Watchkeeper', purpose: 'Monitors overnight logs' },
      { type: 'agent', id: 11, name: 'Auto', purpose: 'Workspace orchestrator' },
      { type: 'agent', id: 25, name: 'Security Analyst', purpose: 'Triages alerts' },
    ]
    const room = { id: 'r3', roomKind: 'acme.crew/review', leftOut: [] }
    createRoom.mockResolvedValue(room)
    const onCreated = show()

    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Custom night review' } })
    fireEvent.change(kindSelect(), { target: { value: 'acme.crew/review' } })

    const crewBox = screen.getByTestId('room-kind-crew')
    expect(within(crewBox).getByText('Watchkeeper')).toBeTruthy()
    expect(within(crewBox).getByText('Monitors overnight logs')).toBeTruthy()
    expect(within(crewBox).getByText('Workspace orchestrator')).toBeTruthy()

    // Remove Auto and add Security Analyst for this room alone
    fireEvent.click(screen.getByRole('button', { name: 'Remove Auto' }))
    fireEvent.click(screen.getByRole('button', { name: 'Add Security Analyst' }))
    expect(within(crewBox).getByText('(changed for this room only)')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Make the room' }))
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith(room))
    expect(createRoom).toHaveBeenCalledWith({
      title: 'Custom night review',
      roomKind: 'acme.crew/review',
      members: [],
      agentIds: [10, 25],
      includeAuto: false,
    })
  })

  it('preserves user crew edits when room kinds refetch in the background', async () => {
    kindsAnswer.data = KINDS_WITH_CREW
    candidatesAnswer.agents = [
      { type: 'agent', id: 10, name: 'Watchkeeper', purpose: 'Monitors overnight logs' },
      { type: 'agent', id: 11, name: 'Auto', purpose: 'Workspace orchestrator' },
      { type: 'agent', id: 25, name: 'Security Analyst', purpose: 'Triages alerts' },
    ]
    const room = { id: 'r4', roomKind: 'acme.crew/review', leftOut: [] }
    createRoom.mockResolvedValue(room)
    const onCreated = vi.fn()
    const { rerender } = render(
      <CreateRoomDialog open onOpenChange={vi.fn()} workspaceId="w1" people={false} agents me={5} onCreated={onCreated} />,
    )

    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Refetch safe' } })
    fireEvent.change(kindSelect(), { target: { value: 'acme.crew/review' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add Security Analyst' }))

    // Simulate React Query refetch returning fresh array references for kinds/crew
    kindsAnswer.data = KINDS_WITH_CREW.map((k) => (k.crew ? { ...k, crew: [...k.crew] } : { ...k }))
    rerender(
      <CreateRoomDialog open onOpenChange={vi.fn()} workspaceId="w1" people={false} agents me={5} onCreated={onCreated} />,
    )

    fireEvent.click(screen.getByRole('button', { name: 'Make the room' }))
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith(room))
    expect(createRoom).toHaveBeenCalledWith({
      title: 'Refetch safe',
      roomKind: 'acme.crew/review',
      members: [],
      agentIds: [10, 11, 25],
      includeAuto: false,
    })
  })
})

describe('CreateRoomDialog agent selection for core kinds (#1808)', () => {
  const KINDS_WITH_CREW = [
    { name: 'channel', label: 'Channel', module: null, auto: false, agents: 0 },
    { name: 'standup', label: 'Stand-up', module: null, auto: false, agents: 0 },
    {
      name: 'acme.crew/review',
      label: 'Review',
      module: 'acme.crew',
      auto: true,
      agents: 1,
      crew: [{ id: 10, name: 'Watchkeeper', purpose: 'Monitors overnight logs', is_auto: false }],
    },
  ]

  it('includes checked agents in POST /api/rooms members for channel and standup rooms', async () => {
    kindsAnswer.data = KINDS_WITH_CREW
    candidatesAnswer.agents = [
      { type: 'agent', id: 10, name: 'Watchkeeper' },
      { type: 'agent', id: 25, name: 'Security Analyst' },
    ]
    const room = { id: 'r5', roomKind: 'standup', leftOut: [] }
    createRoom.mockResolvedValue(room)
    const onCreated = vi.fn()
    render(
      <CreateRoomDialog open onOpenChange={vi.fn()} workspaceId="w1" people={false} agents me={5} onCreated={onCreated} />,
    )

    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Daily standup' } })
    fireEvent.change(kindSelect(), { target: { value: 'standup' } })
    // Check one agent via checkbox control and one via its label
    fireEvent.click(screen.getByRole('checkbox', { name: 'Watchkeeper' }))
    fireEvent.click(screen.getByText('Security Analyst'))

    fireEvent.click(screen.getByRole('button', { name: 'Make the room' }))
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith(room))
    expect(createRoom).toHaveBeenCalledWith({
      title: 'Daily standup',
      roomKind: 'standup',
      members: [
        { type: 'agent', id: 10 },
        { type: 'agent', id: 25 },
      ],
    })
  })

  it('keeps checked agents when switching to a module kind and back to a core kind, without leaking them to module kind submit', async () => {
    kindsAnswer.data = KINDS_WITH_CREW
    candidatesAnswer.agents = [{ type: 'agent', id: 25, name: 'Security Analyst' }]
    const room = { id: 'r6', roomKind: 'channel', leftOut: [] }
    createRoom.mockResolvedValue(room)
    const onCreated = vi.fn()
    render(
      <CreateRoomDialog open onOpenChange={vi.fn()} workspaceId="w1" people={false} agents me={5} onCreated={onCreated} />,
    )

    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Back to channel' } })
    fireEvent.click(screen.getByRole('checkbox', { name: 'Security Analyst' }))
    // Peek at module kind then switch back to channel
    fireEvent.change(kindSelect(), { target: { value: 'acme.crew/review' } })
    fireEvent.change(kindSelect(), { target: { value: 'channel' } })

    fireEvent.click(screen.getByRole('button', { name: 'Make the room' }))
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith(room))
    expect(createRoom).toHaveBeenCalledWith({
      title: 'Back to channel',
      roomKind: 'channel',
      members: [{ type: 'agent', id: 25 }],
    })
  })
})
