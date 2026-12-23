/**
 * PRD-290 §5.4 (US-201) — a room in the list names its kind as the server labels it (`roomKindLabel`): a module's
 * kind by its own label, never by `<module id>/<name>`; from a server that sends no label, core's label or the part
 * of a module kind after `/`.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import React from 'react'
import type { RoomSummary } from '@/lib/rooms/types'
import { roomKindLabel } from '@/lib/rooms/kinds'
import { RoomListItem } from '../room-list-item'

const NO_MESSAGES = 'No messages yet'

function summary(extra: Partial<RoomSummary> = {}): RoomSummary {
  return {
    id: 'r1',
    title: 'Night watch',
    roomKind: 'acme.crew/review',
    createdAt: null,
    updatedAt: null,
    myRole: 'owner',
    memberCount: 2,
    peopleCount: 1,
    agentCount: 1,
    lastMessage: null,
    ...extra,
  }
}

function show(room: RoomSummary) {
  render(<RoomListItem room={room} active={false} unread={false} onOpen={vi.fn()} />)
}

afterEach(() => cleanup())

describe('RoomListItem kind', () => {
  it('names a module kind by the server label', () => {
    show(summary({ roomKindLabel: 'Night review' }))
    expect(screen.getByText(`Night review · ${NO_MESSAGES}`)).toBeTruthy()
    expect(screen.queryByText(/acme\.crew/)).toBeNull()
  })

  it('names a core kind by the server label', () => {
    show(summary({ roomKind: 'standup', roomKindLabel: 'Stand-up' }))
    expect(screen.getByText(`Stand-up · ${NO_MESSAGES}`)).toBeTruthy()
  })
})

describe('roomKindLabel', () => {
  it('prefers the label the server gives', () => {
    expect(roomKindLabel({ roomKind: 'acme.crew/review', roomKindLabel: 'Night review' })).toBe('Night review')
  })

  it('without a server label, never shows the module of a module kind', () => {
    expect(roomKindLabel({ roomKind: 'acme.crew/review' })).toBe('review')
    expect(roomKindLabel({ roomKind: 'channel' })).toBe('Channel')
  })
})

describe('RoomListItem unread badge (Issue #1806)', () => {
  it('shows the persisted unreadCount badge when inactive and hides it when active', () => {
    render(<RoomListItem room={summary({ unreadCount: 3 })} active={false} unread={false} onOpen={vi.fn()} />)
    expect(screen.getByLabelText('3 unread')).toHaveTextContent('3')

    cleanup()
    render(<RoomListItem room={summary({ unreadCount: 3 })} active={true} unread={false} onOpen={vi.fn()} />)
    expect(screen.queryByLabelText('3 unread')).toBeNull()
  })

  it('caps large unread counts at 99+ and falls back to the unread dot for live-only events', () => {
    render(<RoomListItem room={summary({ unreadCount: 120 })} active={false} unread={false} onOpen={vi.fn()} />)
    expect(screen.getByLabelText('120 unread')).toHaveTextContent('99+')

    cleanup()
    render(<RoomListItem room={summary({ unreadCount: 0 })} active={false} unread={true} onOpen={vi.fn()} />)
    expect(screen.getByRole('img', { name: 'Unread' })).toBeTruthy()
  })
})

describe('RoomListItem on the accent (PRD-315 2.15)', () => {
  const said = summary({
    myMuted: true,
    lastMessage: { id: 'm1', author: { type: 'user', id: 7, name: 'Sam' }, text: 'Two orders bounced', createdAt: '2026-10-01T09:00:00Z' },
  })

  /** The room's small print: the hash mark, the muted mark, the time and the preview. */
  function smallPrint(active: boolean): Element[] {
    const { container } = render(<RoomListItem room={said} active={active} unread={false} onOpen={vi.fn()} />)
    const row = container.querySelector('button')
    const marks = Array.from(row?.querySelectorAll('svg') ?? [])
    const words = Array.from(row?.querySelectorAll('span.text-xs') ?? [])
    expect([marks.length, words.length]).toEqual([2, 2])
    return [...marks, ...words]
  }

  it("writes the open room's small print in the accent's own text colour, never in the muted one", () => {
    for (const part of smallPrint(true)) {
      expect(part).toHaveClass('text-accent-foreground')
      expect(part).not.toHaveClass('text-muted-foreground')
    }
  })

  it('keeps the other rooms muted', () => {
    for (const part of smallPrint(false)) expect(part).toHaveClass('text-muted-foreground')
  })
})
