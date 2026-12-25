'use client'

/**
 * Keeps the card of a Mission with the chat it was made in. The mission store shows one Mission at a time for the whole
 * app and outlives the chat page, so a chat that comes on screen brings back its own Mission, or shows none: one made
 * in another chat, or outside the chat, is not drawn in it.
 */
import { useLayoutEffect, useRef } from 'react'

import { useMissionStore } from '@/stores/mission-store'

/** What a Mission's card needs to know of the conversation on screen: `key` stays the same for as long as it is on screen. */
interface OnScreen {
  readonly key: string
  /** null: a new chat, which has no id yet. */
  readonly chatId: string | null
}

/** The new chat among the chats that have a Mission. It has no id yet, and gives way to any chat that is opened. */
const NEW_CHAT = ''

/** Give it the conversation on screen, the core's or an installed theme's; null while none is. */
export function useChatMission(view: OnScreen | null): void {
  const missionId = useMissionStore((s) => s.activePlanningMissionId)
  const shown = useRef<OnScreen | null>(null)

  useLayoutEffect(() => {
    const before = shown.current
    shown.current = view
    if (!view) return
    const { chatMissions, keepChatMission, setActivePlanningMissionId } = useMissionStore.getState()
    const chatId = view.chatId ?? NEW_CHAT
    // A new chat right after another conversation is a fresh one; with nothing before it, it may be the one that was left.
    const isFresh = view.chatId === null && before !== null
    const kept = isFresh ? null : chatMissions[chatId] ?? null
    // Still on screen: what the store shows was made here, also when a new chat has just got its id.
    const mission = before?.key === view.key ? missionId : kept
    if (view.chatId !== null) keepChatMission(NEW_CHAT, null)
    keepChatMission(chatId, mission)
    if (mission !== missionId) setActivePlanningMissionId(mission)
  }, [view, missionId])
}
