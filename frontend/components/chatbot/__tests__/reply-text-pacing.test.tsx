/**
 * A reply being written is drawn at most once every DRAW_EVERY_MS, whatever the number of chunks: each draw parses the
 * whole text. A stream that never pauses still moves on screen, and the last words are drawn the moment the reply ends.
 */
import React from 'react'
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/types'

const parsed = vi.hoisted(() => ({ texts: [] as string[] }))
vi.mock('react-markdown', () => ({
  default: ({ children }: { children: string }) => {
    parsed.texts.push(children)
    return <div data-testid="words">{children}</div>
  },
}))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }) }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: vi.fn() } }))
vi.mock('framer-motion', () => ({ motion: { div: ({ children }: { children: React.ReactNode }) => <div>{children}</div> } }))
vi.mock('../message-actions', () => ({ MessageActions: () => null }))

import { Message } from '../message'
import { DRAW_EVERY_MS, ReplyText } from '../reply-text'

const words = () => screen.getByTestId('words').textContent
const pass = (ms: number) => act(() => { vi.advanceTimersByTime(ms) })

beforeEach(() => {
  vi.useFakeTimers()
  parsed.texts = []
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('ReplyText while the reply is being written', () => {
  it('draws the chunks that arrive between two draws together', () => {
    const { rerender } = render(<ReplyText text="a" streaming />)
    rerender(<ReplyText text="ab" streaming />)
    for (const text of ['abc', 'abcd', 'abcde']) rerender(<ReplyText text={text} streaming />)
    expect(parsed.texts).toEqual(['a', 'ab'])

    pass(DRAW_EVERY_MS + 1)
    expect(words()).toBe('abcde')
    expect(parsed.texts).toEqual(['a', 'ab', 'abcde'])
  })

  it('keeps moving under a stream that never pauses', () => {
    const chunkEveryMs = DRAW_EVERY_MS / 4
    const chunks = 40
    let text = 'x'
    const { rerender } = render(<ReplyText text={text} streaming />)
    for (let chunk = 0; chunk < chunks; chunk += 1) {
      text += 'x'
      rerender(<ReplyText text={text} streaming />)
      pass(chunkEveryMs)
      expect(text.length - (words() ?? '').length).toBeLessThanOrEqual(5)
    }
    expect(parsed.texts.length).toBeLessThan(chunks / 2)
  })

  it('draws the last words at once when the reply ends', () => {
    const { rerender } = render(<ReplyText text="a" streaming />)
    rerender(<ReplyText text="ab" streaming />)
    rerender(<ReplyText text="ab, and the end" streaming />)
    expect(words()).toBe('ab')

    rerender(<ReplyText text="ab, and the end" streaming={false} />)
    expect(words()).toBe('ab, and the end')
  })

  it('draws the last words when the stream goes quiet without ending', () => {
    const { rerender } = render(<ReplyText text="a" streaming />)
    rerender(<ReplyText text="ab" streaming />)
    rerender(<ReplyText text="ab, and the end" streaming />)
    pass(DRAW_EVERY_MS + 1)
    expect(words()).toBe('ab, and the end')
  })
})

describe('ReplyText once the reply is done', () => {
  it('draws a new text at once, and the same text never again', () => {
    const { rerender } = render(<ReplyText text="a" streaming={false} />)
    rerender(<ReplyText text="b" streaming={false} />)
    expect(words()).toBe('b')
    rerender(<ReplyText text="b" streaming={false} />)
    expect(parsed.texts).toEqual(['a', 'b'])
  })

  it('takes the images out of the words', () => {
    render(<ReplyText text={'Here it is. ![A chart](https://example.com/chart.png)'} streaming={false} />)
    expect(words()).toBe('Here it is.')
    expect(screen.getByRole('img', { name: 'A chart' })).toHaveAttribute('src', 'https://example.com/chart.png')
  })
})

describe('Message', () => {
  const props = { chatId: 'c1', setMessages: vi.fn(), regenerate: vi.fn() }
  const reply = (text: string) =>
    ({ id: 'a1', role: 'assistant', content: text, parts: [{ type: 'text', text }] }) as unknown as ChatMessage

  it('paces the reply being written, and shows all of it once it is done', () => {
    const { rerender } = render(<Message {...props} message={reply('one')} isLoading />)
    rerender(<Message {...props} message={reply('one two')} isLoading />)
    rerender(<Message {...props} message={reply('one two three')} isLoading />)
    rerender(<Message {...props} message={reply('one two three four')} isLoading />)
    expect(parsed.texts).toEqual(['one', 'one two'])

    rerender(<Message {...props} message={reply('one two three four')} isLoading={false} />)
    expect(words()).toBe('one two three four')
    expect(parsed.texts).toHaveLength(3)
  })
})
