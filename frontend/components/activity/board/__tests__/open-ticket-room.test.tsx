/**
 * PRD-297 Wave 5 (US-501, §5.8, D8) — opening a room from a ticket.
 *
 * Covers:
 * - "Open a room" button shown for editors/owners when rooms are enabled; hidden for viewers or when rooms are off.
 * - Clickable linked-room link shown when the ticket already has `linked_room` (replaces the button).
 * - OpenTicketRoomDialog fetches offered kinds (core + enabled module kinds), previews a module kind's crew,
 *   posts via `openRoomFromTicket`, surfaces `leftOut` warnings, invalidates board + room caches, and navigates
 *   to `/rooms?room=<id>`.
 * - Refusal from the server renders in an alert without closing the dialog.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React, { type ReactNode } from 'react'
import type { BoardTask } from '@/types/board'
import type { OpenedTicketRoom, RoomKindOption } from '@/lib/rooms/types'

type Role = 'owner' | 'admin' | 'editor' | 'viewer'
type WorkspaceState = { workspace: { id: string; role: Role; rooms?: boolean }; isLoading: boolean; canEdit: boolean } | null

const state = vi.hoisted(() => ({
  workspace: null as WorkspaceState,
  kinds: undefined as readonly RoomKindOption[] | undefined,
  openRoomFromTicket: vi.fn(),
  push: vi.fn(),
  toastWarning: vi.fn(),
}))

vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => state.workspace }))
vi.mock('@/hooks/use-room-kinds', () => ({ useRoomKinds: () => ({ data: state.kinds }) }))
vi.mock('@/lib/rooms/api', () => ({ openRoomFromTicket: (...args: unknown[]) => state.openRoomFromTicket(...args) }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: state.push }) }))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: unknown; children: ReactNode }) => <a href={String(href)} {...rest}>{children}</a>,
}))
vi.mock('sonner', () => ({
  toast: {
    warning: (...args: unknown[]) => state.toastWarning(...args),
    success: vi.fn(),
    error: vi.fn(),
  },
}))
vi.mock('@/components/ui/dialog', () => ({
  Dialog: ({ open, children }: { open: boolean; children: ReactNode }) => (open ? <div>{children}</div> : null),
  DialogContent: ({ children }: { children: ReactNode }) => <div>{children}</div>,
  DialogHeader: ({ children }: { children: ReactNode }) => <div>{children}</div>,
  DialogTitle: ({ children }: { children: ReactNode }) => <h2>{children}</h2>,
  DialogDescription: ({ children }: { children: ReactNode }) => <p>{children}</p>,
  DialogFooter: ({ children }: { children: ReactNode }) => <div>{children}</div>,
}))
vi.mock('@/components/ui/select', () => ({
  Select: ({ value, onValueChange, children }: { value: string; onValueChange: (v: string) => void; children: ReactNode }) => (
    <select aria-label="Kind" value={value} onChange={(e) => onValueChange(e.target.value)}>{children}</select>
  ),
  SelectTrigger: () => null,
  SelectValue: () => null,
  SelectContent: ({ children }: { children: ReactNode }) => <>{children}</>,
  SelectItem: ({ value, children }: { value: string; children: ReactNode }) => <option value={value}>{children}</option>,
}))
vi.mock('../card-knowledge-button', () => ({ CardKnowledgeButton: () => null, offersKnowledge: () => false }))
vi.mock('../ticket-actions-menu', () => ({
  useAgentChoices: () => [],
  useTicketActions: () => ({ busy: false, assignTo: vi.fn(), cancelIt: vi.fn() }),
}))

import { OPEN_ROOM_FAILED, OpenTicketRoomDialog } from '../open-ticket-room-dialog'
import { TicketActionsBar } from '../ticket-actions-bar'

const MODULE_KINDS: readonly RoomKindOption[] = [
  { name: 'channel', label: 'Channel', module: null, auto: false, agents: 0 },
  { name: 'standup', label: 'Stand-up', module: null, auto: false, agents: 0 },
  {
    name: 'acme.cases/triage',
    label: 'Case triage',
    module: 'acme.cases',
    auto: true,
    agents: 1,
    crew: [
      { id: 11, name: 'Investigator', purpose: 'Checks webhook logs', is_auto: false },
      { id: 1, name: 'Auto', purpose: 'Coordinates the workspace', is_auto: true },
    ],
  },
]

const OPENED_ROOM: OpenedTicketRoom = {
  id: 'room-abc',
  title: '#0042 Webhook retry failure',
  roomKind: 'acme.cases/triage',
  roomKindLabel: 'Case triage',
  createdAt: null,
  updatedAt: null,
  myRole: 'owner',
  memberCount: 3,
  peopleCount: 1,
  agentCount: 2,
  members: [],
  linked_task: { id: 42, number: '#0042', title: 'Webhook retry failure' },
  leftOut: [],
  alreadyLinked: false,
}

function makeTask(over: Partial<BoardTask> = {}): BoardTask {
  return {
    id: '42',
    type: 'task',
    name: 'Webhook retry failure',
    description: 'Payload failed twice.',
    status: 'inbox',
    priority: 'medium',
    tags: [],
    review_mode: 'auto',
    source_id: '42',
    number: '#0042',
    ...over,
  }
}

function withQueryClient(node: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}>{node}</QueryClientProvider>)
}

afterEach(() => {
  cleanup()
  state.workspace = null
  state.kinds = undefined
  state.openRoomFromTicket.mockReset()
  state.push.mockReset()
  state.toastWarning.mockReset()
})

describe('TicketActionsBar room control (PRD-297 US-501)', () => {
  it('shows Open a room for editors/owners when rooms are enabled, and hides it for viewers or when rooms are off', () => {
    state.workspace = { workspace: { id: 'w1', role: 'editor', rooms: true }, isLoading: false, canEdit: true }
    withQueryClient(<TicketActionsBar task={makeTask()} />)
    expect(screen.getByTestId('open-room-button')).toBeInTheDocument()

    cleanup()
    state.workspace = { workspace: { id: 'w1', role: 'viewer', rooms: true }, isLoading: false, canEdit: false }
    withQueryClient(<TicketActionsBar task={makeTask()} />)
    expect(screen.queryByTestId('open-room-button')).not.toBeInTheDocument()

    cleanup()
    state.workspace = { workspace: { id: 'w1', role: 'owner', rooms: false }, isLoading: false, canEdit: true }
    withQueryClient(<TicketActionsBar task={makeTask()} />)
    expect(screen.queryByTestId('open-room-button')).not.toBeInTheDocument()
  })

  it('shows a clickable link to the linked room when already opened and hides Open a room', () => {
    state.workspace = { workspace: { id: 'w1', role: 'editor', rooms: true }, isLoading: false, canEdit: true }
    withQueryClient(
      <TicketActionsBar
        task={makeTask({
          linked_room: { id: 'room-abc', title: '#0042 Webhook retry failure', room_kind: 'channel', room_kind_label: 'Channel' },
        })}
      />,
    )
    expect(screen.queryByTestId('open-room-button')).not.toBeInTheDocument()
    const link = screen.getByTestId('linked-room-link')
    expect(link).toHaveAttribute('href', '/rooms?room=room-abc')
    expect(link).toHaveTextContent('#0042 Webhook retry failure')
  })
})

describe('OpenTicketRoomDialog (PRD-297 US-501)', () => {
  it('offers core and module kinds, previews module crew, opens the room and navigates to it', async () => {
    state.kinds = MODULE_KINDS
    state.openRoomFromTicket.mockResolvedValue({
      ...OPENED_ROOM,
      leftOut: [{ name: 'Watchkeeper', reason: 'The agent is paused.' }],
    })
    const onOpenChange = vi.fn()

    withQueryClient(
      <OpenTicketRoomDialog task={makeTask()} open onOpenChange={onOpenChange} workspaceId="w1" />,
    )

    const select = screen.getByLabelText('Kind')
    expect(screen.getAllByRole('option').map((o) => o.textContent)).toEqual(['Channel', 'Stand-up', 'Case triage'])
    expect(screen.queryByTestId('ticket-room-crew')).not.toBeInTheDocument()

    fireEvent.change(select, { target: { value: 'acme.cases/triage' } })
    const crewBox = screen.getByTestId('ticket-room-crew')
    expect(crewBox).toHaveTextContent('Investigator')
    expect(crewBox).toHaveTextContent('Checks webhook logs')
    expect(crewBox).toHaveTextContent('Auto')

    fireEvent.click(screen.getByRole('button', { name: 'Open the room' }))

    await waitFor(() => expect(state.openRoomFromTicket).toHaveBeenCalledWith('42', { roomKind: 'acme.cases/triage' }))
    await waitFor(() => expect(state.push).toHaveBeenCalledWith('/rooms?room=room-abc'))
    expect(onOpenChange).toHaveBeenCalledWith(false)
    expect(state.toastWarning).toHaveBeenCalledWith(expect.stringContaining('Watchkeeper'))
  })

  it('shows the server refusal in an alert without closing when opening fails', async () => {
    state.kinds = MODULE_KINDS
    state.openRoomFromTicket.mockRejectedValue(Object.assign(new Error('HTTP 409'), { body: { detail: 'This ticket already has a room.' } }))
    const onOpenChange = vi.fn()

    withQueryClient(
      <OpenTicketRoomDialog task={makeTask()} open onOpenChange={onOpenChange} workspaceId="w1" />,
    )

    fireEvent.click(screen.getByRole('button', { name: 'Open the room' }))
    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('This ticket already has a room.')
    expect(onOpenChange).not.toHaveBeenCalledWith(false)
    expect(state.push).not.toHaveBeenCalled()
    expect(OPEN_ROOM_FAILED).toBeTruthy()
  })
})
