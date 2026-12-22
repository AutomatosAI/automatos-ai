/**
 * PRD-289 Wave 1 (US-108) — one message: its author's name and whether a person or an agent, its time, the message it
 * answers, and its text. A removed message is one muted line with no author; a message with no author is by a former
 * member. In the list, an unread room carries the chat's unread mark.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import React from 'react'
import { FORMER_MEMBER, REMOVED_MESSAGE } from '@/lib/rooms/constants'
import { toMessageViews, type ShownMessage } from '@/lib/rooms/message-view'
import type { RoomSummary } from '@/lib/rooms/types'
import { RoomMessageItem } from '../room-message'
import { RoomListItem } from '../room-list-item'

afterEach(cleanup)

const AT = '2026-12-01T10:00:00+00:00'

function message(id: string, over: Partial<ShownMessage>): ShownMessage {
  return { id, role: 'user', author: null, mentions: [], replyTo: null, parts: [{ type: 'text', text: 'hi' }], createdAt: AT, ...over }
}

function showAll(messages: readonly ShownMessage[]) {
  render(<ol>{toMessageViews(messages, 5).map((view) => <RoomMessageItem key={view.id} view={view} />)}</ol>)
}

describe('RoomMessageItem', () => {
  it('shows a person’s and an agent’s message with who wrote it and what it answers', () => {
    showAll([
      message('m1', { author: { type: 'user', id: 5, name: 'Rita' }, parts: [{ type: 'text', text: 'What changed?' }] }),
      message('m2', { role: 'assistant', author: { type: 'agent', id: 7, name: 'Auto' }, replyTo: 'm1', parts: [{ type: 'text', text: 'Two things.' }] }),
    ])
    expect(screen.getByText('Rita (you)')).toBeTruthy()
    expect(screen.getByText('Person')).toBeTruthy()
    expect(screen.getByText('Auto')).toBeTruthy()
    expect(screen.getByText('Agent')).toBeTruthy()
    expect(screen.getByText('Answers Rita: What changed?')).toBeTruthy()
    expect(screen.getByText('Two things.')).toBeTruthy()
    expect(screen.getAllByRole('listitem')[0].querySelector('time')?.getAttribute('datetime')).toBe(AT)
  })

  it('shows a removed message as one line with no author', () => {
    showAll([message('m1', { author: { type: 'user', id: 9, name: 'Gone' }, parts: [{ type: 'removed' }] })])
    const item = screen.getByRole('listitem')
    expect(item.textContent).toBe(REMOVED_MESSAGE)
    expect(screen.queryByText('Gone')).toBeNull()
  })

  it('names a message with no author a former member', () => {
    showAll([message('m1', { author: null, parts: [{ type: 'text', text: 'Old news' }] })])
    expect(screen.getAllByText(FORMER_MEMBER)).toHaveLength(1)
    expect(screen.getByText('Old news')).toBeTruthy()
  })

  it('renders a wide 7-column markdown table in an overflow-x-auto wrapper with non-wrapping headers', () => {
    const tableMarkdown = [
      '| ID | Title | Status | Service | Severity | Owner | Updated At |',
      '| --- | --- | --- | --- | --- | --- | --- |',
      '| INC-1042 | Checkout timeouts | Investigating | payments-api | SEV-1 | Platform | 2026-12-10 14:30 UTC |',
    ].join('\n')

    showAll([
      message('m1', {
        role: 'assistant',
        author: { type: 'agent', id: 7, name: 'Ops' },
        parts: [{ type: 'text', text: tableMarkdown }],
      }),
    ])

    const table = screen.getByRole('table')
    expect(table).toHaveClass('min-w-full', '[overflow-wrap:normal]')

    const scrollWrapper = table.parentElement
    expect(scrollWrapper).not.toBeNull()
    expect(scrollWrapper!).toHaveClass('overflow-x-auto', 'max-w-full')

    const headers = screen.getAllByRole('columnheader')
    expect(headers).toHaveLength(7)
    expect(headers.map((th) => th.textContent)).toEqual([
      'ID',
      'Title',
      'Status',
      'Service',
      'Severity',
      'Owner',
      'Updated At',
    ])
    for (const th of headers) {
      expect(th).toHaveClass('whitespace-nowrap')
    }

    const item = screen.getByRole('listitem')
    const bubbleColumn = item.querySelector(':scope > div')
    expect(bubbleColumn).toHaveClass('min-w-0', 'flex-1')
  })

  it('renders an accessible Reply button only when canPost is true and the message is neither removed nor pending', () => {
    const onReply = vi.fn()
    const messages: ShownMessage[] = [
      message('m1', { role: 'assistant', author: { type: 'agent', id: 7, name: 'Auto' }, parts: [{ type: 'text', text: 'Need logs?' }] }),
      message('m2', { author: { type: 'user', id: 5, name: 'Rita' }, parts: [{ type: 'text', text: 'Sending' }], pending: true }),
      message('m3', { author: { type: 'user', id: 9, name: 'Gone' }, parts: [{ type: 'removed' }] }),
    ]
    const views = toMessageViews(messages, 5)
    render(
      <ol>
        {views.map((view) => (
          <RoomMessageItem key={view.id} view={view} canPost onReply={onReply} />
        ))}
      </ol>,
    )
    const buttons = screen.getAllByRole('button', { name: /reply/i })
    expect(buttons).toHaveLength(1)
    expect(buttons[0]).toHaveAccessibleName('Reply to Auto')
    buttons[0].click()
    expect(onReply).toHaveBeenCalledWith(views[0])

    cleanup()
    render(
      <ol>
        {views.map((view) => (
          <RoomMessageItem key={view.id} view={view} canPost={false} onReply={onReply} />
        ))}
      </ol>,
    )
    expect(screen.queryByRole('button', { name: /reply/i })).toBeNull()
  })
})

describe('RoomListItem', () => {
  const summary: RoomSummary = {
    id: 'r1',
    title: 'Launch',
    roomKind: 'standup',
    createdAt: AT,
    updatedAt: AT,
    myRole: 'member',
    memberCount: 2,
    peopleCount: 1,
    agentCount: 1,
    lastMessage: { id: 'm1', author: null, text: 'Done', createdAt: AT },
  }

  it('marks an unread room, and shows its kind and newest message', () => {
    const onOpen = vi.fn()
    render(<ul><RoomListItem room={summary} active={false} unread onOpen={onOpen} /></ul>)
    expect(screen.getByLabelText('Unread')).toBeTruthy()
    expect(screen.getByText(`Stand-up · ${FORMER_MEMBER}: Done`)).toBeTruthy()
    screen.getByRole('button').click()
    expect(onOpen).toHaveBeenCalledWith('r1')
  })

  it('has no unread mark once read', () => {
    render(<ul><RoomListItem room={summary} active unread={false} onOpen={vi.fn()} /></ul>)
    expect(screen.queryByLabelText('Unread')).toBeNull()
    expect(screen.getByRole('button')).toHaveAttribute('aria-current', 'page')
  })
})
