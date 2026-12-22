/**
 * PRD-315 2.13: a chat's list stays at its latest message until the person scrolls up, and nothing moves
 * them after that. jsdom lays nothing out, so the list's sizes are set by hand and a browser's own limits
 * on scrolling are played here.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createLatestFollower } from '../latest-follower'

const VIEW = 400

/** The size watchers the follower started, so a test can say "something grew". */
let watchers: { grew: () => void; watched: Element[]; stopped: boolean }[]

class SizeWatcher {
  private readonly entry: (typeof watchers)[number]
  constructor(grew: () => void) {
    this.entry = { grew, watched: [], stopped: false }
    watchers.push(this.entry)
  }
  observe(node: Element) { this.entry.watched.push(node) }
  unobserve() {}
  disconnect() { this.entry.stopped = true }
}

/** A scrolling list `height` tall, seen through a `VIEW` tall window. */
function list(height: number) {
  const node = document.createElement('div')
  node.appendChild(document.createElement('div'))
  document.body.appendChild(node)
  const size = { height, view: VIEW }
  let top = 0
  Object.defineProperties(node, {
    scrollHeight: { get: () => size.height },
    clientHeight: { get: () => size.view },
    scrollTop: { get: () => top, set: (next: number) => { top = Math.max(0, Math.min(next, size.height - size.view)) } },
  })
  /** The content is taller, and the page has not been told yet. */
  const grewUntold = (by: number) => { size.height += by }
  return {
    node,
    grewUntold,
    /** The content's height changed, as when a message, a picture or a card arrives. */
    grows(by: number) {
      grewUntold(by)
      watchers.filter((watcher) => !watcher.stopped).forEach((watcher) => watcher.grew())
    },
    /** The person scrolls to `next`; the browser tells the list. */
    personScrollsTo(next: number) {
      node.scrollTop = next
      node.dispatchEvent(new Event('scroll'))
    },
    fromEnd: () => size.height - size.view - top,
  }
}

beforeEach(() => {
  watchers = []
  vi.stubGlobal('ResizeObserver', SizeWatcher)
})

afterEach(() => {
  vi.unstubAllGlobals()
  document.body.innerHTML = ''
})

function opened(height = 2000) {
  const atLatest = vi.fn()
  const follower = createLatestFollower(atLatest)
  const chat = list(height)
  follower.attach(chat.node)
  return { follower, chat, atLatest }
}

describe('opening a chat', () => {
  it('shows its latest message, set in one step', () => {
    const { chat, atLatest } = opened()
    expect(chat.fromEnd()).toBe(0)
    expect(atLatest).toHaveBeenLastCalledWith(true)
  })

  it('stays at the end while pictures and cards grow after the load', () => {
    const { chat } = opened()
    chat.grows(300)
    chat.grows(700)
    expect(chat.fromEnd()).toBe(0)
  })

  it('does not take growth for scrolling when it hears of its own scroll late', () => {
    const { chat } = opened()
    chat.grewUntold(300)
    chat.node.dispatchEvent(new Event('scroll'))
    chat.grows(300)
    expect(chat.fromEnd()).toBe(0)
  })
})

describe('reading further up', () => {
  it('is not interrupted when a message arrives', () => {
    const { chat, follower, atLatest } = opened()
    chat.personScrollsTo(500)
    expect(atLatest).toHaveBeenLastCalledWith(false)

    chat.grows(300)
    follower.settle()

    expect(chat.node.scrollTop).toBe(500)
    expect(atLatest).toHaveBeenLastCalledWith(false)
  })

  it('counts from the first small scroll up, before the browser has told the page of it', () => {
    const { chat } = opened()
    chat.node.scrollTop = 1580
    chat.grows(300)
    expect(chat.node.scrollTop).toBe(1580)
  })

  it('ends when the person scrolls back down to the end', () => {
    const { chat, atLatest } = opened()
    chat.personScrollsTo(500)
    chat.personScrollsTo(1570)
    expect(atLatest).toHaveBeenLastCalledWith(true)
    chat.grows(300)
    expect(chat.fromEnd()).toBe(0)
  })

  it('ends when the person goes to the latest message', () => {
    const { chat, follower } = opened()
    chat.personScrollsTo(500)
    follower.goToLatest('auto')
    expect(chat.fromEnd()).toBe(0)
    chat.grows(300)
    expect(chat.fromEnd()).toBe(0)
  })
})

describe('another layout takes the list over', () => {
  it('shows the end when the person was there', () => {
    const { follower } = opened()
    const beside = list(3000)
    follower.attach(beside.node)
    expect(beside.fromEnd()).toBe(0)
  })

  it('keeps the place of someone reading further up, and lets go of the first list', () => {
    const { chat, follower, atLatest } = opened()
    chat.personScrollsTo(500)
    const beside = list(3000)
    follower.attach(beside.node)
    expect(beside.fromEnd()).toBe(1100)

    chat.personScrollsTo(1600)
    expect(atLatest).toHaveBeenLastCalledWith(false)
    expect(watchers[0].stopped).toBe(true)
  })
})

it('works in a browser that cannot watch sizes', () => {
  vi.stubGlobal('ResizeObserver', undefined)
  const { chat, follower } = opened()
  chat.grows(300)
  follower.settle()
  expect(chat.fromEnd()).toBe(0)
})
