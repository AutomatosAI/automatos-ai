'use client'

/**
 * A chat opened while the server is still writing its reply (the page was reloaded or left mid-turn): a typing
 * placeholder holds the reply's place until the reply is saved, Stop is pressed or five minutes have passed.
 *
 * `chat_changed` says when it is saved, but only a page with the event stream open hears it (the floating chat has
 * none), and only from the moment it listens. So while it waits the chat also looks for itself: soon after it opens,
 * then less and less often.
 */
import { type Dispatch, type SetStateAction, useCallback, useEffect, useRef, useState } from 'react'

import { newestTurnIsAnswered, withMissingSaved } from '@/lib/chat/saved-messages'
import type { ChatMessage } from '@/types'

const AWAITING_REPLY_ID = 'awaiting-reply'
/** Give up waiting after this long (the turn itself is capped server-side). */
const GIVE_UP_MS = 5 * 60_000
const FIRST_LOOK_MS = 2_000
const LOOK_SLOWDOWN = 1.5
const SLOWEST_LOOK_MS = 15_000

const PLACEHOLDER = { id: AWAITING_REPLY_ID, role: 'assistant', content: '', parts: [] } as ChatMessage

const withoutPlaceholder = (messages: ChatMessage[]) => messages.filter((m) => m.id !== AWAITING_REPLY_ID)

/** While `waiting`, `look` now and then; when the time is up `giveUp`, even if a look never came back, and look a last time. */
function useLooksWhileWaiting(waiting: boolean, look: () => Promise<void>, giveUp: () => void): void {
  useEffect(() => {
    if (!waiting) return
    let ended = false
    let nextLook: ReturnType<typeof setTimeout>
    const lookIn = (delay: number) => {
      nextLook = setTimeout(async () => {
        await look()
        if (!ended) lookIn(Math.min(delay * LOOK_SLOWDOWN, SLOWEST_LOOK_MS))
      }, delay)
    }
    lookIn(FIRST_LOOK_MS)
    const timeUp = setTimeout(() => {
      giveUp()
      void look()
    }, GIVE_UP_MS)
    return () => {
      ended = true
      clearTimeout(nextLook)
      clearTimeout(timeUp)
    }
  }, [waiting, look, giveUp])
}

interface AwaitedReplyOptions {
  readonly chatId: string
  readonly initiallyAwaiting: boolean
  readonly setMessages: Dispatch<SetStateAction<ChatMessage[]>>
}

export function useAwaitedReply({ chatId, initiallyAwaiting, setMessages }: AwaitedReplyOptions) {
  const [awaitingReply, setAwaitingReply] = useState(initiallyAwaiting)
  // Read by callbacks that must see the wait end at once, before the next render.
  const awaitingRef = useRef(initiallyAwaiting)
  const chatIdRef = useRef(chatId)
  chatIdRef.current = chatId

  useEffect(() => {
    if (!awaitingRef.current) return
    setMessages((prev) => (prev.some((m) => m.id === AWAITING_REPLY_ID) ? prev : [...prev, PLACEHOLDER]))
  }, [setMessages])

  const stopAwaiting = useCallback(() => {
    if (!awaitingRef.current) return
    awaitingRef.current = false
    setAwaitingReply(false)
    setMessages(withoutPlaceholder)
  }, [setMessages])

  /** Bring in what the server has saved in this chat and the screen lacks; the awaited reply ends the wait. */
  const catchUp = useCallback(async () => {
    if (!chatId) return
    try {
      const { getChatMessages } = await import('@/lib/chat/api')
      const saved = await getChatMessages(chatId)
      if (chatIdRef.current !== chatId) return // the screen moved to another conversation meanwhile
      if (awaitingRef.current && newestTurnIsAnswered(saved)) {
        awaitingRef.current = false
        setAwaitingReply(false)
        setMessages(saved)
        return
      }
      setMessages((prev) => withMissingSaved(prev, saved))
    } catch (error) {
      // The messages still come with the next look, the next change or a reload.
      console.warn('[Chat] could not read the saved messages', error)
    }
  }, [chatId, setMessages])

  useLooksWhileWaiting(awaitingReply, catchUp, stopAwaiting)

  return { awaitingReply, awaitingRef, stopAwaiting, catchUp }
}
