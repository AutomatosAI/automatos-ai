'use client'

import { useState } from 'react'
import { toast } from 'sonner'
import { getChat, getChatMessages } from '@/lib/chat/api'
import type { Chat, ChatMessage } from '@/types'

interface OpenThreadOptions {
  /** The chat on screen: pressing it again reads nothing, it only calls `onOpened`. */
  readonly currentChatId?: string
  readonly onSelectChat?: (chat: Chat, messages: ChatMessage[]) => void
  readonly onOpened?: () => void
}

export interface OpenThread {
  /** The chat being read; another press waits for it. */
  readonly openingId: string | null
  /** Opens a chat: its messages, and the chat itself when the list does not hold it (`known`). */
  readonly open: (chatId: string, known?: Chat) => Promise<void>
}

/** Opens a chat from a list of chats, in Studio's threads panel and Classic's sidebar. */
export function useOpenThread({ currentChatId, onSelectChat, onOpened }: OpenThreadOptions): OpenThread {
  const [openingId, setOpeningId] = useState<string | null>(null)

  const open = async (chatId: string, known?: Chat) => {
    if (chatId === currentChatId) {
      onOpened?.()
      return
    }
    if (openingId) return
    setOpeningId(chatId)
    try {
      const [chat, messages] = await Promise.all([known ?? getChat(chatId), getChatMessages(chatId)])
      onSelectChat?.(chat, messages)
      onOpened?.()
    } catch (error) {
      console.error('[threads] the chat could not be opened:', error)
      toast.error('Failed to load chat')
    } finally {
      setOpeningId(null)
    }
  }

  return { openingId, open }
}
