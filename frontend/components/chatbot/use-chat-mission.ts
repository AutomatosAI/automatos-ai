'use client'

/**
 * Keeps the card of a Mission with the chat it was made in. The mission store holds one Mission for the whole app and
 * outlives the chat page, so a chat that comes on screen drops a Mission that was made in another chat, or outside the
 * chat, before it is drawn. The page remembers where the Mission was made, so coming back to that chat still shows it.
 */
import { useLayoutEffect, useRef } from 'react'

import { useMissionStore } from '@/stores/mission-store'

import type { ShownConversation } from './use-shown-conversation'

interface MissionHome {
  readonly missionId: string
  /** null: a new chat, which has no id yet. */
  readonly chatId: string | null
}

/** Where the store's one Mission was made: kept here because the page may be left and opened again. */
let missionHome: MissionHome | null = null

/** Give it the conversation on screen; null while none is. */
export function useChatMission(view: ShownConversation | null): void {
  const missionId = useMissionStore((s) => s.activePlanningMissionId)
  const setMission = useMissionStore((s) => s.setActivePlanningMissionId)
  const shownKey = useRef<string | null>(null)

  useLayoutEffect(() => {
    if (!view) return
    const arrived = shownKey.current !== view.key
    // Every new chat has the id null: only the one the page opens with can be the one it was left with.
    const isFreshChat = view.chatId === null && shownKey.current !== null
    shownKey.current = view.key
    const madeHere = missionHome?.missionId === missionId && missionHome?.chatId === view.chatId && !isFreshChat
    if (arrived && missionId !== null && !madeHere) {
      setMission(null)
      return
    }
    // Made while this chat is on screen; and a new chat that gets its id takes its Mission along.
    missionHome = missionId === null ? null : { missionId, chatId: view.chatId }
  }, [view, missionId, setMission])
}
