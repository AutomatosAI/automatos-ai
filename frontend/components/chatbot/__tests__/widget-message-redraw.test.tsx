/** The floating chat draws again on every typed letter: a message that did not change has its markdown read once. */
import React from 'react'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/types'

const parsed = vi.hoisted(() => ({ texts: [] as string[] }))
vi.mock('react-markdown', () => ({
  default: ({ children }: { children: string }) => {
    parsed.texts.push(children)
    return <div>{children}</div>
  },
}))

import { WidgetMessage } from '../widget-message'

const reply = (id: string, content: string) => ({ id, role: 'assistant', content, parts: [] }) as unknown as ChatMessage

function Conversation({ messages, typed }: { messages: ChatMessage[]; typed: string }) {
  return (
    <div>
      {messages.map((message) => <WidgetMessage key={message.id} message={message} />)}
      <input aria-label="Message" readOnly value={typed} />
    </div>
  )
}

beforeEach(() => {
  parsed.texts = []
})
afterEach(cleanup)

describe('WidgetMessage', () => {
  it('is not drawn again while the person types, or while another message grows', () => {
    const done = reply('a1', 'Done.')
    const growing = reply('a2', 'Look')
    const { rerender } = render(<Conversation messages={[done, growing]} typed="" />)
    rerender(<Conversation messages={[done, growing]} typed="h" />)
    rerender(<Conversation messages={[done, growing]} typed="hi" />)
    expect(parsed.texts).toEqual(['Done.', 'Look'])

    rerender(<Conversation messages={[done, reply('a2', 'Looking')]} typed="hi" />)
    expect(parsed.texts).toEqual(['Done.', 'Look', 'Looking'])
    expect(screen.getByText('Looking')).toBeInTheDocument()
  })
})
