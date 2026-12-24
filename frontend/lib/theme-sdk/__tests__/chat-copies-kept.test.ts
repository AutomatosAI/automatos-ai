/**
 * The SDK copies the conversation for a theme on every chunk of a reply. A message that did not change keeps its copy,
 * the same object, so a theme can skip drawing it again; anything its copy shows that changes makes a new one.
 */
import { describe, expect, it, vi } from 'vitest'

import type { ChatConversationView } from '@/lib/chat-controller/view-model'
import type { FiledApproval } from '@/lib/chat/approvals'
import type { ChatMessage } from '@/types'

import { hostMessages, type ControllerReading } from '../internal/chat-view'
import { replySourceOf } from '../internal/reply-source'

const answered = vi.fn()
const closed = vi.fn()
const NAMED = { key: 'c1', chatId: 'c1', title: null } as unknown as ChatConversationView
const NOT_NAMED_YET = { ...NAMED, chatId: null }

function message(id: string, role: 'user' | 'assistant', text: string): ChatMessage {
  return { id, role, content: text, parts: [{ type: 'text', text }] } as unknown as ChatMessage
}

function card(status: string): FiledApproval {
  return { kind: 'tool', key: 'grant-1', replyId: 'r1', status, filedAt: new Date(0), data: {} } as unknown as FiledApproval
}

interface Around {
  readonly streaming?: boolean
  readonly stopped?: boolean
  readonly title?: string
  readonly cards?: readonly FiledApproval[]
}

/** The controller as it reads after a chunk: its lists are new arrays each time. */
function reading(messages: ChatMessage[], { streaming = false, stopped = false, title, cards = [] }: Around = {}): ControllerReading {
  return {
    messages,
    streaming,
    isStopped: (id: string) => stopped && id === 'r1',
    deliverablesOf: (id: string) => (title !== undefined && id === 'r1' ? [{ id: 'd-1', title, kind: 'document' }] : []),
    approvals: { of: (id: string) => cards.filter((filed) => filed.replyId === id), loose: [], answered, closed, waiting: false },
  } as unknown as ControllerReading
}

describe('hostMessages, called again on every chunk of a reply', () => {
  it('keeps the copy of every message but the one that grew', () => {
    const ask = message('u1', 'user', 'Find me a laptop')
    const done = message('r1', 'assistant', 'Here are three')
    const around = { streaming: true, title: 'Shortlist', cards: [card('waiting')] }
    const before = hostMessages(reading([ask, done, message('r2', 'assistant', 'One')], around), NAMED).list
    const after = hostMessages(reading([ask, done, message('r2', 'assistant', 'One more')], around), NAMED).list

    expect(after[0]).toBe(before[0])
    expect(after[1]).toBe(before[1])
    expect(after[2]).not.toBe(before[2])
    expect(after[2]).toMatchObject({ text: 'One more', writing: true })
    expect(replySourceOf(after[1])?.message).toBe(done)
  })

  it('makes the copy again when what it shows around the message changes', () => {
    const reply = message('r1', 'assistant', 'Here are three')
    const copy = (around: Around, view = NAMED) => hostMessages(reading([reply], around), view).list[0]

    expect(copy({ streaming: true }).writing).toBe(true)
    expect(copy({}).writing).toBe(false)
    expect(copy({ stopped: true }).stopped).toBe(true)
    expect(copy({ title: 'Shortlist' }).deliverables).toEqual([{ id: 'd-1', title: 'Shortlist', kind: 'document' }])
    expect(copy({ title: 'Final list' }).deliverables).toEqual([{ id: 'd-1', title: 'Final list', kind: 'document' }])
    expect(copy({ cards: [card('waiting')] }).approvals[0].status).toBe('waiting')
    expect(copy({ cards: [card('answered')] }).approvals[0].status).toBe('answered')
    expect(copy({}).approvals).toEqual([])
  })

  it('makes the copies again once the backend names the new chat', () => {
    const reply = message('r1', 'assistant', 'Here are three')
    const unnamed = hostMessages(reading([reply]), NOT_NAMED_YET).list[0]
    const named = hostMessages(reading([reply]), NAMED).list[0]
    expect(replySourceOf(unnamed)?.chatId).toBe('')
    expect(replySourceOf(named)?.chatId).toBe('c1')
  })
})
