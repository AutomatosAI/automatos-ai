'use client'

import { type RefObject, useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import { dropFromThreadLists, renameInThreadLists } from '@/hooks/use-thread-list'
import { deleteChat, renameChat } from '@/lib/chat/api'
import { useChatSessionStore } from '@/stores/chat-session-store'

export const DELETE_FAILED = 'The chat could not be deleted'

/** The chat a menu is for. */
export interface ThreadRef {
  readonly id: string
  readonly title: string
}

type Asked = { readonly what: 'rename' | 'delete'; readonly thread: ThreadRef }

export interface ThreadActions {
  /** The dialog asked for last, and for which chat; it stays named while the dialog fades out. */
  readonly asked: Asked | null
  readonly open: boolean
  /** Names given on this page: they win over a title read before the rename. */
  readonly renamed: Readonly<Record<string, string>>
  /** `opener` is the button that was pressed: the keyboard goes back to it when the dialog closes. */
  readonly ask: (what: Asked['what'], thread: ThreadRef, opener: HTMLElement | null) => void
  readonly close: () => void
  readonly rename: (title: string) => Promise<void>
  readonly remove: () => Promise<void>
}

interface ThreadActionsOptions {
  /** The chat is gone from the backend and from the lists. */
  readonly onDeleted: (chatId: string) => void
  /** Takes the keyboard when the pressed button left with its chat. */
  readonly fallback: RefObject<HTMLElement>
}

/** Gives the keyboard back once the dialog has let go of it. */
function focusSoon(opener: HTMLElement | null, fallback: RefObject<HTMLElement>): void {
  window.setTimeout(() => (opener?.isConnected ? opener : fallback.current)?.focus(), 0)
}

/**
 * PRD-315 5.1: rename and delete for any chat in a list, and for the open chat in Studio's bar. One rename dialog
 * and one delete question serve them all (`ThreadDialogs`).
 */
export function useThreadActions({ onDeleted, fallback }: ThreadActionsOptions): ThreadActions {
  const client = useQueryClient()
  const [asked, setAsked] = useState<Asked | null>(null)
  const [open, setOpen] = useState(false)
  const [renamed, setRenamed] = useState<Readonly<Record<string, string>>>({})
  const opener = useRef<HTMLElement | null>(null)

  const close = () => {
    setOpen(false)
    focusSoon(opener.current, fallback)
  }

  const rename = async (title: string) => {
    if (!asked) return
    const { id } = asked.thread
    const saved = await renameChat(id, title)
    setRenamed((names) => ({ ...names, [id]: saved }))
    useChatSessionStore.getState().setTitles({ [id]: saved })
    renameInThreadLists(client, id, saved)
    toast.success('Chat renamed')
  }

  const remove = async () => {
    if (!asked) return
    const { id } = asked.thread
    try {
      await deleteChat(id)
    } catch (error) {
      toast.error(DELETE_FAILED)
      throw error // the question stays open, so the person can try again
    }
    dropFromThreadLists(client, id)
    onDeleted(id)
    toast.success('Chat deleted')
  }

  return {
    asked,
    open,
    renamed,
    ask: (what, thread, pressed) => {
      opener.current = pressed
      setAsked({ what, thread })
      setOpen(true)
    },
    close,
    rename,
    remove,
  }
}
