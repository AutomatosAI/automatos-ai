/**
 * PRD-315 2.13, 2.14, 2.27: the chat opens at its latest message in every layout that lists messages, the
 * arrow back to it stands on the message box, and the everyday layout offers Launch as Mission like the
 * other two. How the place is kept is lib/chat/__tests__/latest-follower.test.ts's.
 */
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ScrollToLatest } from '../scroll-to-latest'
import { useLatestMessageScroll } from '../use-latest-message-scroll'

const HEIGHT = 2000

interface ThreadProps {
  messages: string[]
  sending?: boolean
  wide?: boolean
}

/** A chat as chat.tsx builds one: one hook, and the list in whichever layout is on screen. */
function Thread({ messages, sending = false, wide = false }: ThreadProps) {
  const { scroller, atLatest, goToLatest } = useLatestMessageScroll({
    firstMessageId: messages[0], latestMessageId: messages[messages.length - 1], sending,
  })
  const lines = <div>{messages.map((message) => <p key={message}>{message}</p>)}</div>
  return (
    <>
      {wide ? <section><div {...scroller} data-testid="list">{lines}</div></section> : <div {...scroller} data-testid="list">{lines}</div>}
      <ScrollToLatest shown={!atLatest} onClick={goToLatest} />
    </>
  )
}

const list = () => screen.getByTestId('list')
const arrow = () => screen.queryByRole('button', { name: 'Scroll to latest messages' })

function personScrollsTo(top: number) {
  list().scrollTop = top
  fireEvent.scroll(list())
}

beforeEach(() => {
  vi.spyOn(Element.prototype, 'scrollHeight', 'get').mockReturnValue(HEIGHT)
  vi.spyOn(Element.prototype, 'clientHeight', 'get').mockReturnValue(400)
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe('the chat stands at its latest message', () => {
  it('when it opens, with no arrow', () => {
    render(<Thread messages={['one', 'two']} />)
    expect(list().scrollTop).toBe(HEIGHT)
    expect(arrow()).toBeNull()
  })

  it('when another chat is opened, wherever the last one was left', () => {
    const { rerender } = render(<Thread messages={['one', 'two']} />)
    personScrollsTo(300)
    rerender(<Thread messages={['three', 'four']} />)
    expect(list().scrollTop).toBe(HEIGHT)
  })

  it('when the person sends a message, also from further up', () => {
    const { rerender } = render(<Thread messages={['one', 'two']} />)
    personScrollsTo(300)
    rerender(<Thread messages={['one', 'two', 'mine']} sending />)
    expect(list().scrollTop).toBe(HEIGHT)
  })

  it('when another layout takes over the list', () => {
    const { rerender } = render(<Thread messages={['one', 'two']} />)
    rerender(<Thread messages={['one', 'two']} wide />)
    expect(list().scrollTop).toBe(HEIGHT)
  })
})

describe('someone reading further up', () => {
  it('is not moved when a message arrives or a reply ends', () => {
    const { rerender } = render(<Thread messages={['one', 'two']} sending />)
    personScrollsTo(300)
    rerender(<Thread messages={['one', 'two', 'from Auto']} />)
    expect(list().scrollTop).toBe(300)
  })

  it('gets the arrow, and it takes them to the end', () => {
    const scrollTo = vi.fn()
    render(<Thread messages={['one', 'two']} />)
    list().scrollTo = scrollTo
    personScrollsTo(300)
    act(() => { arrow()?.click() })
    expect(scrollTo).toHaveBeenCalledWith({ top: HEIGHT, behavior: 'smooth' })
  })
})

it('the arrow stands on the row above the message box, whatever the height of the box', () => {
  render(<ScrollToLatest shown onClick={() => undefined} />)
  const holder = arrow()?.parentElement
  expect(holder).toHaveClass('absolute', 'inset-x-0', 'bottom-2')
  expect(holder?.parentElement).toHaveClass('relative', 'h-0', 'pointer-events-none')
  expect(arrow()).toHaveClass('pointer-events-auto')
})

describe('chat.tsx', () => {
  const source = readFileSync(path.resolve(__dirname, '..', 'chat.tsx'), 'utf8')
  const count = (text: string) => source.split(text).length - 1

  it('keeps the place, and offers Launch as Mission, in each of the three layouts that list messages', () => {
    expect(count('{messages.map((message, index) => (')).toBe(3)
    expect(count('{...scroller}')).toBe(3)
    expect(count('onLaunchAsMission={handleLaunchPlanAsMission}')).toBe(3)
  })

  it('puts the arrow between the messages and the message box', () => {
    expect(source).toMatch(/<ScrollToLatest [^\n]+\/>\s+\{\/\* Input Area \*\/\}/)
  })
})
