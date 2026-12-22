/**
 * PRD-289 Wave 1 (US-108) — the open room: a room viewer reads but gets no composer; a member writes; the owner
 * (or a workspace manager) gets Rename and Delete; a room that is gone says so; another person's mention being
 * answered (`turnInFlight`) shows a line, but not while this person is the one streaming.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import React from 'react'
import { useChatApprovalsStore } from '@/lib/chat-controller/approvals'
import type { Room, RoomMessage } from '@/lib/rooms/types'

const state = vi.hoisted(() => ({
  room: null as unknown,
  messages: [] as RoomMessage[],
  error: null as unknown,
  sending: false,
  send: vi.fn(async () => ({ sent: true, error: null })),
}))
const listApprovalGrants = vi.hoisted(() => vi.fn(async () => ({ grants: [] as unknown[] })))

vi.mock('@/lib/api-client', () => ({
  apiClient: { listApprovalGrants },
}))
vi.mock('@/hooks/use-approval-grants', () => ({
  useGrantApproval: () => ({ mutateAsync: vi.fn(), isLoading: false }),
  useDenyApproval: () => ({ mutateAsync: vi.fn(), isLoading: false }),
}))

vi.mock('@/hooks/use-open-room', () => ({
  useOpenRoom: () => ({
    detail: { data: state.room, error: state.error, isInitialLoading: false, refetch: vi.fn() },
    messages: { messages: state.messages, hasMore: false, nextBefore: null, loaded: true, error: null, loadingEarlier: false, reloadLatest: vi.fn(), loadEarlier: vi.fn() },
    send: { own: null, turns: [], sending: state.sending, canStop: false, send: state.send, stop: vi.fn() },
    changed: vi.fn(),
  }),
}))
vi.mock('@/hooks/use-profile', () => ({ useProfile: () => ({ data: { id: 5, name: 'Rita', email: 'rita@example.test' } }) }))
vi.mock('@/lib/auth-edition', async (importOriginal) => ({ ...(await importOriginal<typeof import('@/lib/auth-edition')>()), isLocal: false }))

import { AGENT_ANSWERING } from '../room-message-list'
import { COMPOSER_LABEL } from '../room-composer'
import { READ_ONLY, ROOM_GONE_TITLE, RoomView } from '../room-view'

function room(myRole: string | null, extra: Partial<Room> = {}): Room {
  return {
    id: 'r1',
    title: 'Launch',
    roomKind: 'channel',
    createdAt: null,
    updatedAt: null,
    myRole,
    memberCount: 2,
    peopleCount: 1,
    agentCount: 1,
    members: [
      { type: 'user', id: 5, name: 'Rita', role: myRole ?? 'member', addedAt: null },
      { type: 'agent', id: 7, name: 'Auto', role: 'member', addedAt: null },
    ],
    ...extra,
  }
}

function show(workspaceRole = 'editor') {
  render(<RoomView roomId="r1" workspaceId="w1" workspaceRole={workspaceRole} onBack={vi.fn()} onGone={vi.fn()} />)
}

afterEach(() => {
  cleanup()
  state.send = vi.fn(async () => ({ sent: true, error: null }))
  Object.assign(state, { room: null, messages: [], error: null, sending: false })
  listApprovalGrants.mockReset()
  listApprovalGrants.mockResolvedValue({ grants: [] })
  useChatApprovalsStore.setState({ filed: [] })
})

describe('RoomView', () => {
  it('gives a room viewer no composer', () => {
    state.room = room('viewer')
    show()
    expect(screen.queryByLabelText(COMPOSER_LABEL)).toBeNull()
    expect(screen.getByText(READ_ONLY)).toBeTruthy()
  })

  it('gives a member the composer, and no room actions', () => {
    state.room = room('member')
    show()
    expect(screen.getByLabelText(COMPOSER_LABEL)).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Room actions' })).toBeNull()
  })

  it('gives the room’s owner, or a workspace admin, the room actions', () => {
    state.room = room('owner')
    show()
    expect(screen.getByRole('button', { name: 'Room actions' })).toBeTruthy()
    cleanup()
    state.room = room('member')
    show('admin')
    expect(screen.getByRole('button', { name: 'Room actions' })).toBeTruthy()
  })

  it('says a room is gone when the read answers 404', () => {
    state.error = Object.assign(new Error('HTTP 404'), { status: 404, body: { detail: 'Room not found' } })
    show()
    expect(screen.getByText(ROOM_GONE_TITLE)).toBeTruthy()
  })

  it('shows that an agent is answering, unless this person is the one streaming', () => {
    state.room = room('member', { turnInFlight: true })
    show()
    expect(screen.getByText(AGENT_ANSWERING)).toBeTruthy()
    cleanup()
    state.sending = true
    show()
    expect(screen.queryByText(AGENT_ANSWERING)).toBeNull()
  })

  it('shows a module kind by the label the server gives it, never by the module and name', () => {
    state.room = room('member', { roomKind: 'acme.crew/review', roomKindLabel: 'Night review' })
    show()
    expect(screen.getByText('Night review')).toBeTruthy()
    expect(screen.queryByText(/acme\.crew/)).toBeNull()
  })

  it('excludes paused and inactive agents from the @ mention picker while keeping active ones', () => {
    state.room = room('member', {
      members: [
        { type: 'user', id: 5, name: 'Rita', role: 'member', addedAt: null },
        { type: 'agent', id: 7, name: 'Auto', role: 'member', addedAt: null, status: 'active', canAnswer: true },
        { type: 'agent', id: 8, name: 'Watchkeeper', role: 'member', addedAt: null, status: 'paused', canAnswer: false },
        { type: 'agent', id: 9, name: 'Retired', role: 'member', addedAt: null, status: 'inactive', canAnswer: false },
      ],
    })
    show()
    const box = screen.getByLabelText(COMPOSER_LABEL)
    fireEvent.change(box, { target: { value: '@' } })
    const options = screen.getAllByRole('option').map((option) => option.textContent ?? '')
    expect(options).toEqual(['AutoAgent'])
  })

  it('shows a subtle clickable link back to the linked ticket in the header when linked_task is present (PRD-297 US-501)', () => {
    state.room = room('owner', {
      linked_task: { id: 42, number: '#0042', title: 'Webhook retry failure' },
    })
    show()
    const link = screen.getByTestId('linked-task-link')
    expect(link).toHaveAttribute('href', '/command-center/board?task_id=42')
    expect(link).toHaveTextContent('#0042')
    expect(link).toHaveTextContent('Webhook retry failure')

    cleanup()
    state.room = room('owner', { linked_task: null })
    show()
    expect(screen.queryByTestId('linked-task-link')).toBeNull()
  })

  it('hydrates pending room approval cards on reload and clears them on room switch (Issue #1805)', async () => {
    state.room = room('member')
    listApprovalGrants
      .mockResolvedValueOnce({
        grants: [
          {
            id: 501,
            workspace_id: 'w1',
            subject_type: 'tool_call',
            subject_id: 'sandbox_create:501',
            tool_name: 'sandbox_create',
            risk_tier: 'internal_write',
            agent_id: 7,
            status: 'pending',
            kind: 'approval',
            reason: 'Create sandbox',
            question_md: 'Create python sandbox',
            expires_at: '2099-01-01T00:00:00Z',
            details: { action: 'sandbox_create', params: { template: 'python' }, room_id: 'r1' },
          },
        ],
      })
      .mockResolvedValueOnce({ grants: [] })

    const { rerender } = render(
      <RoomView roomId="r1" workspaceId="w1" workspaceRole="editor" onBack={vi.fn()} onGone={vi.fn()} />,
    )

    await waitFor(() => {
      expect(screen.getByTestId('room-approvals')).toBeTruthy()
      expect(screen.getByText('Create python sandbox')).toBeTruthy()
      expect(screen.getByRole('button', { name: /Approve & run/i })).toBeTruthy()
    })

    state.room = room('member', { id: 'r2', title: 'Other' })
    rerender(<RoomView roomId="r2" workspaceId="w1" workspaceRole="editor" onBack={vi.fn()} onGone={vi.fn()} />)

    await waitFor(() => {
      expect(screen.queryByTestId('room-approvals')).toBeNull()
    })
  })

  it('attaches @Agent and replyTo when replying to an eligible agent, skips @mention for human/inactive agents, and clears on room switch', async () => {
    state.room = room('member', {
      members: [
        { type: 'user', id: 5, name: 'Rita', role: 'member', addedAt: null },
        { type: 'user', id: 6, name: 'Sam', role: 'member', addedAt: null },
        { type: 'agent', id: 7, name: 'Auto', role: 'member', addedAt: null, status: 'active', canAnswer: true },
        { type: 'agent', id: 8, name: 'PausedBot', role: 'member', addedAt: null, status: 'paused', canAnswer: false },
      ],
    })
    state.messages = [
      {
        id: 'm-agent',
        role: 'assistant',
        author: { type: 'agent', id: 7, name: 'Auto' },
        mentions: [],
        replyTo: null,
        parts: [{ type: 'text', text: 'Should I pull the last 50 logs?' }],
        createdAt: '2026-12-10T10:00:00Z',
      },
      {
        id: 'm-human',
        role: 'user',
        author: { type: 'user', id: 6, name: 'Sam' },
        mentions: [],
        replyTo: null,
        parts: [{ type: 'text', text: 'Checking Grafana now.' }],
        createdAt: '2026-12-10T10:01:00Z',
      },
      {
        id: 'm-paused',
        role: 'assistant',
        author: { type: 'agent', id: 8, name: 'PausedBot' },
        mentions: [],
        replyTo: null,
        parts: [{ type: 'text', text: 'Earlier alert.' }],
        createdAt: '2026-12-10T10:02:00Z',
      },
    ]

    const { rerender } = render(
      <RoomView roomId="r1" workspaceId="w1" workspaceRole="editor" onBack={vi.fn()} onGone={vi.fn()} />,
    )
    const box = screen.getByLabelText(COMPOSER_LABEL) as HTMLTextAreaElement

    // 1. Reply to eligible active agent -> attaches @Auto and sets reply banner
    fireEvent.click(screen.getByRole('button', { name: 'Reply to Auto' }))
    expect(document.activeElement).toBe(box)
    expect(box.value).toBe('@Auto ')
    expect(screen.getByTestId('room-reply-banner')).toHaveTextContent('Replying to Auto: Should I pull the last 50 logs?')

    fireEvent.change(box, { target: { value: '@Auto Yes please' } })
    fireEvent.keyDown(box, { key: 'Enter' })
    await waitFor(() =>
      expect(state.send).toHaveBeenCalledWith({
        text: '@Auto Yes please',
        mentions: [{ type: 'agent', id: 7 }],
        replyTo: 'm-agent',
      }),
    )

    // 2. Reply to human -> sets reply banner without inserting any @mention
    fireEvent.click(screen.getByRole('button', { name: 'Reply to Sam' }))
    expect(box.value).toBe('')
    expect(screen.getByTestId('room-reply-banner')).toHaveTextContent('Replying to Sam: Checking Grafana now.')

    // 3. Reply to paused/inactive agent -> sets reply banner without inserting invalid @PausedBot
    fireEvent.click(screen.getByRole('button', { name: 'Reply to PausedBot' }))
    expect(box.value).toBe('')
    expect(screen.getByTestId('room-reply-banner')).toHaveTextContent('Replying to PausedBot: Earlier alert.')

    // 4. Switching rooms clears replyTarget
    state.room = room('member', { id: 'r2', title: 'Other' })
    rerender(<RoomView roomId="r2" workspaceId="w1" workspaceRole="editor" onBack={vi.fn()} onGone={vi.fn()} />)
    await waitFor(() => expect(screen.queryByTestId('room-reply-banner')).toBeNull())
  })
})
