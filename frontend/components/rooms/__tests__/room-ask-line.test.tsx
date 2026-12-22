/**
 * PRD-289 Wave 2 (D14, US-205) — an ask between agents and its answer, each one line in the room's list, in time
 * order where their messages are. The line names both agents and the ask's state; it is closed at first and opens to
 * the text (aria-expanded says which); a waiting ask shows the spinner; a person's message is drawn whole, as before.
 */
import { afterEach, describe, expect, it } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import React from 'react'
import { ASK_REASONS } from '@/lib/rooms/ask-copy'
import { toMessageViews, type ShownMessage } from '@/lib/rooms/message-view'
import type { AskState } from '@/lib/rooms/types'
import { MESSAGE_ID, PART } from '@/lib/chat/__tests__/grill-me-fixtures'
import type { RoomInterviews } from '../room-message'
import { RoomMessageList } from '../room-message-list'

afterEach(cleanup)

const SCOUT = { type: 'agent' as const, id: 3, name: 'Scout' }
const ADA = { type: 'agent' as const, id: 4, name: 'Ada' }
const ASK_TEXT = 'Which flights are late today?'
const ANSWER_TEXT = 'Two of them, both from Lisbon.'

function message(id: string, minute: number, over: Partial<ShownMessage>): ShownMessage {
  return {
    id,
    role: 'assistant',
    author: SCOUT,
    mentions: [],
    replyTo: null,
    parts: [{ type: 'text', text: `text of ${id}` }],
    createdAt: `2026-12-03T10:0${minute}:00+00:00`,
    ...over,
  }
}

function askMessage(state: AskState, reason: string | null = null): ShownMessage {
  return message('q1', 1, {
    ask: { id: 'a1', state, reason, to: ADA, waits: false, replyMessageId: null },
    parts: [{ type: 'text', text: ASK_TEXT }],
  })
}

function showAll(messages: readonly ShownMessage[], interviews?: RoomInterviews) {
  const views = toMessageViews(messages, 5)
  return render(<RoomMessageList views={views} hasMore={false} loadingEarlier={false} onLoadEarlier={() => {}} answering={false} interviews={interviews} />)
}

describe('an ask’s line', () => {
  it('is closed at first and opens to the ask’s text', () => {
    showAll([askMessage('answered')])
    const toggle = screen.getByRole('button', { name: 'Scout asked Ada' })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByText(ASK_TEXT)).toBeNull()
    expect(screen.getByText('answered')).toBeTruthy()

    fireEvent.click(toggle)
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByText(ASK_TEXT)).toBeTruthy()

    fireEvent.click(toggle)
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
  })

  it('shows a waiting ask in progress with the spinner', () => {
    showAll([askMessage('waiting')])
    const item = screen.getByRole('listitem')
    expect(screen.getByText('waiting')).toBeTruthy()
    expect(item.querySelector('svg.animate-spin')).not.toBeNull()
    expect(item).toHaveAttribute('aria-busy', 'true')
  })

  it('has no spinner once it is answered, refused or timed out', () => {
    showAll([askMessage('timed_out')])
    const item = screen.getByRole('listitem')
    expect(screen.getByText('timed out')).toBeTruthy()
    expect(item.querySelector('svg.animate-spin')).toBeNull()
    expect(item).not.toHaveAttribute('aria-busy')
  })

  it('says why a refused ask was refused when the reason is known', () => {
    showAll([askMessage('refused', 'not_in_room')])
    expect(screen.getByText('refused')).toBeTruthy()
    expect(screen.getByText(ASK_REASONS.get('not_in_room') as string)).toBeTruthy()
  })
})

describe('the answer’s line', () => {
  it('sits in time order, closed, and opens to the answer’s text', () => {
    showAll([
      message('m0', 0, { role: 'user', author: { type: 'user', id: 5, name: 'Rita' }, parts: [{ type: 'text', text: 'Check the flights' }] }),
      askMessage('answered'),
      message('r1', 2, { author: ADA, replyTo: 'q1', parts: [{ type: 'text', text: ANSWER_TEXT }] }),
    ])
    const items = screen.getAllByRole('listitem')
    expect(items).toHaveLength(3)
    expect(items[0].textContent).toContain('Check the flights')
    expect(items[1].getAttribute('data-ask-line')).toBe('ask')
    expect(items[2].getAttribute('data-ask-line')).toBe('answer')

    const toggle = screen.getByRole('button', { name: 'Ada answered Scout' })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByText(ANSWER_TEXT)).toBeNull()
    fireEvent.click(toggle)
    expect(screen.getByText(ANSWER_TEXT)).toBeTruthy()
  })

  it('is an ordinary agent message when its ask is not loaded', () => {
    showAll([message('r1', 2, { author: ADA, replyTo: 'q-older', parts: [{ type: 'text', text: ANSWER_TEXT }] })])
    expect(screen.queryByRole('button', { name: 'Ada answered Scout' })).toBeNull()
    expect(screen.getByText(ANSWER_TEXT)).toBeTruthy()
    expect(screen.getByText('Answers an earlier message')).toBeTruthy()
    expect(screen.getByRole('listitem').getAttribute('data-ask-line')).toBeNull()
  })

  it('shows an interview the answer carries while the line is closed', () => {
    showAll(
      [
        askMessage('answered'),
        message(MESSAGE_ID, 2, { author: ADA, replyTo: 'q1', parts: [{ type: 'text', text: ANSWER_TEXT }, PART] }),
      ],
      { nameOf: () => 'Rita', onStale: () => {}, send: async () => true },
    )
    expect(screen.getByRole('button', { name: 'Ada answered Scout' })).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByText(ANSWER_TEXT)).toBeNull()
    expect(screen.getByText(PART.title)).toBeTruthy()
  })
})
