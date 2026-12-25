/**
 * While an agent's reply is written in a room, only that reply has its markdown read again: the messages already there
 * are drawn from what was read before, also when the server sends the same messages again. Their "2m ago" keeps up.
 */
import React from 'react'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const parsed = vi.hoisted(() => ({ texts: [] as string[] }))
vi.mock('react-markdown', () => ({
  default: ({ children }: { children: string }) => {
    parsed.texts.push(children)
    return <p>{children}</p>
  },
}))

import { toMessageViews } from '@/lib/rooms/message-view'
import { withPending } from '@/lib/rooms/pending'
import type { RoomMessage } from '@/lib/rooms/types'
import { RoomMessageItem } from '../room-message'

const ME = 5
const AT = '2026-12-01T10:00:00+00:00'

function saved(id: string, text: string): RoomMessage {
  return {
    id, role: 'user', author: { type: 'user', id: ME, name: 'Rita' }, mentions: [], replyTo: null,
    parts: [{ type: 'text', text }], createdAt: AT,
  }
}

function Room({ messages, reply }: { messages: readonly RoomMessage[]; reply: string }) {
  const turns = [{ agentId: 7, agentName: 'Auto', replyTo: 'm2', text: reply }]
  const views = toMessageViews(withPending({ saved: messages, own: null, turns, me: ME, myName: 'Rita' }), ME)
  return <ol>{views.map((view) => <RoomMessageItem key={view.id} view={view} />)}</ol>
}

beforeEach(() => {
  parsed.texts = []
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('a room while a reply is written', () => {
  it('reads only the growing reply again', () => {
    const messages = [saved('m1', 'Good morning'), saved('m2', 'What changed?')]
    const { rerender } = render(<Room messages={messages} reply="Two" />)
    rerender(<Room messages={messages} reply="Two things" />)
    rerender(<Room messages={messages} reply="Two things." />)
    expect(parsed.texts).toEqual(['Good morning', 'What changed?', 'Two', 'Two things', 'Two things.'])
    expect(screen.getByText('Two things.')).toBeInTheDocument()
  })

  it('does not read the same words again when the server sends the messages again', () => {
    const { rerender } = render(<Room messages={[saved('m1', 'Good morning')]} reply="Two" />)
    rerender(<Room messages={[saved('m1', 'Good morning')]} reply="Two" />)
    expect(parsed.texts).toEqual(['Good morning', 'Two'])
  })

  it('keeps the time of an unchanged message up to date', () => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-12-01T10:02:00Z'))
    const messages = [saved('m1', 'Good morning')]
    const { rerender } = render(<Room messages={messages} reply="Two" />)
    const time = () => screen.getAllByRole('listitem')[0].querySelector('time')?.textContent
    const before = time()

    vi.setSystemTime(new Date('2026-12-01T15:02:00Z'))
    rerender(<Room messages={messages} reply="Two things" />)
    expect(time()).not.toBe(before)
  })
})
