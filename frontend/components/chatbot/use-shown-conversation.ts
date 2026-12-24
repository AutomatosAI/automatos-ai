'use client'

/**
 * The conversation on screen, in the chat page and in Auto's floating panel: the one the session store points at,
 * read from the server when the pointer moves.
 *
 * A new chat gets its id from the first frame of its first reply. The conversation on screen then keeps its `key`, so
 * its component stays mounted: the reply goes on streaming, and the picked agent and typed words stay (`named`). Any
 * other move of the pointer (a tab, the history, a link, a live call) puts another conversation on screen, under a new
 * key.
 *
 * A chat that is gone (deleted, or in another workspace) loses its tab. One that could not be read for another reason
 * (offline, the API restarting) keeps it, and `retry` reads it again.
 */
import { useCallback, useEffect, useRef, useState, type MutableRefObject } from 'react'

import { getChat, getChatMessages } from '@/lib/chat/api'
import { refusalOf } from '@/lib/proactive/wire'
import { useChatSessionStore } from '@/stores/chat-session-store'
import type { Chat, ChatMessage } from '@/types'

interface Conversation {
  /** null: a new chat, which has no id yet. */
  readonly chatId: string | null
  readonly chat: Chat | null
  readonly messages: ChatMessage[]
  /** The server is still writing a reply (the page was reloaded or left mid-turn). */
  readonly awaitingReply: boolean
}

export interface ShownConversation extends Conversation {
  /** React's key for the conversation: the same for as long as it is on screen. */
  readonly key: string
}

interface ShownConversationOptions {
  readonly hydrated: boolean
  /** A stored chat was read, just before it shows. Give it a function that stays the same. */
  readonly onLoaded?: (chat: Chat) => void
  /** A chat was gone, and its tab closes. Give it a function that stays the same. */
  readonly onGone?: () => void
}

export interface ShownConversationState {
  /** null while the first conversation is read, or when it could not be. */
  readonly view: ShownConversation | null
  readonly failed: boolean
  readonly retry: () => void
  /** A fresh new chat, also when one is on screen already. */
  readonly startNew: () => void
  /** A chat picked from a list that has read its messages. */
  readonly open: (chat: Chat, messages: ChatMessage[]) => void
  /** The reply streaming in the conversation on screen said which chat it belongs to. */
  readonly named: (chatId: string) => void
  /** Takes the conversation off the screen, and shows the active one afresh. */
  readonly reset: () => void
}

/** Null: a new chat is on screen. Undefined: nothing is. */
type ShownId = string | null | undefined

const NEW_CHAT: Conversation = { chatId: null, chat: null, messages: [], awaitingReply: false }
/** Not found, or not this person's or workspace's: asking again answers the same. */
const GONE_STATUSES: ReadonlySet<number> = new Set([403, 404])

function isGone(error: unknown): boolean {
  const status = refusalOf(error)?.status ?? null
  return status !== null && GONE_STATUSES.has(status)
}

function useScreen() {
  const [view, setView] = useState<ShownConversation | null>(null)
  // A ref: a frame of the stream moves it before React has drawn the new id.
  const shownId = useRef<ShownId>(undefined)
  const shows = useRef(0)

  const show = useCallback((next: Conversation | null) => {
    shownId.current = next?.chatId
    shows.current += 1
    setView(next && { ...next, key: `conversation-${shows.current}` })
  }, [])

  const rename = useCallback((chatId: string) => {
    shownId.current = chatId
    setView((current) => current && { ...current, chatId })
  }, [])

  return { view, shownId, show, rename }
}

interface LoadHandlers {
  readonly loaded: (conversation: Conversation & { readonly chat: Chat }) => void
  readonly failed: (error: unknown) => void
}

/** The chat and its messages together; the returned function drops a late answer. */
function readConversation(chatId: string, { loaded, failed }: LoadHandlers): () => void {
  let cancelled = false
  Promise.all([getChat(chatId), getChatMessages(chatId)])
    .then(([chat, messages]) => {
      if (!cancelled) loaded({ chatId, chat, messages, awaitingReply: Boolean(chat.turnInFlight) })
    })
    .catch((error: unknown) => {
      if (!cancelled) failed(error)
    })
  return () => {
    cancelled = true
  }
}

interface FollowOptions extends ShownConversationOptions {
  readonly shownId: MutableRefObject<ShownId>
  readonly show: (next: Conversation | null) => void
}

/** Shows the active conversation of the session store whenever it is not the one on screen. */
function useFollowActive({ hydrated, onLoaded, onGone, shownId, show }: FollowOptions) {
  const activeChatId = useChatSessionStore((s) => s.session.activeChatId)
  const closeTab = useChatSessionStore((s) => s.closeTab)
  const setTitles = useChatSessionStore((s) => s.setTitles)
  const [failedId, setFailedId] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (!hydrated || activeChatId === shownId.current) return
    setFailedId(null)
    if (activeChatId === null) {
      show(NEW_CHAT)
      return
    }
    return readConversation(activeChatId, {
      loaded: (conversation) => {
        if (shownId.current === activeChatId) return // picked from the history meanwhile
        onLoaded?.(conversation.chat)
        setTitles({ [activeChatId]: conversation.chat.title })
        show(conversation)
      },
      failed: (error) => {
        if (shownId.current === activeChatId) return
        console.error('Failed to load conversation:', error)
        if (isGone(error)) {
          onGone?.()
          closeTab(activeChatId)
          return
        }
        show(null)
        setFailedId(activeChatId)
      },
    })
  }, [hydrated, activeChatId, attempt, shownId, show, onLoaded, onGone, closeTab, setTitles])

  const again = useCallback(() => setAttempt((count) => count + 1), [])
  return { failed: failedId !== null && failedId === activeChatId, again }
}

export function useShownConversation(options: ShownConversationOptions): ShownConversationState {
  const { view, shownId, show, rename } = useScreen()
  const { failed, again } = useFollowActive({ ...options, shownId, show })
  const newDraft = useChatSessionStore((s) => s.newDraft)
  const openChat = useChatSessionStore((s) => s.openChat)
  const setTitles = useChatSessionStore((s) => s.setTitles)

  const startNew = useCallback(() => {
    newDraft()
    show(NEW_CHAT)
  }, [newDraft, show])

  const open = useCallback((chat: Chat, messages: ChatMessage[]) => {
    if (shownId.current !== chat.id) {
      show({ chatId: chat.id, chat, messages, awaitingReply: Boolean(chat.turnInFlight) })
    }
    setTitles({ [chat.id]: chat.title })
    openChat(chat.id)
  }, [shownId, show, setTitles, openChat])

  const named = useCallback((chatId: string) => {
    const { session, chatIdAssigned } = useChatSessionStore.getState()
    // The person has already chosen another chat, which is on its way: the reply does not pull them back.
    if (session.activeChatId !== shownId.current && session.activeChatId !== chatId) return
    if (shownId.current !== chatId) rename(chatId)
    chatIdAssigned(chatId)
  }, [shownId, rename])

  const reset = useCallback(() => {
    show(null)
    again()
  }, [show, again])

  return { view, failed: failed && view === null, retry: again, startNew, open, named, reset }
}
