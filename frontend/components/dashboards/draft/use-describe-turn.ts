'use client'

/**
 * PRD-300 §5.13 (US-213, US-214) — one turn with Auto from a dashboard screen, in React: Data's `describeDashboard`
 * with a Stop. While it runs the screen reads `running` and `doing` (the latest progress or narration line, or null
 * before the first); a draft is handed to `onDraft` as it arrives. The promise ends with how the turn ended, the chat's
 * id and Auto's closing words (its whole answer, narration taken out), which the screen's note holds.
 *
 * What goes to Auto is only what `describeDashboard` writes from the request: the person's sentence and the names of
 * the dashboard and tile it is about, and, beside the words, the change waiting unsaved for that dashboard when one
 * does (its document, never its figures). Nothing else a screen reads or draws is passed here. Leaving the screen stops
 * the turn.
 */
import { useCallback, useEffect, useRef, useState } from 'react'

import {
  describeDashboard,
  type DescribeOutcome,
  type DescribeRequest,
} from '@/lib/dashboards/describe'
import type { DashboardDraft } from '@/lib/dashboards/types'

export interface TurnEnd {
  readonly outcome: DescribeOutcome
  /** The chat the turn was in: the next turn continues it. */
  readonly chatId: string | null
  /** Auto's closing words, trimmed; empty when it said nothing. */
  readonly words: string
}

export interface DescribeTurn {
  readonly running: boolean
  /** What Auto is doing now, or null before it says. */
  readonly doing: string | null
  readonly start: (request: DescribeRequest, onDraft: (draft: DashboardDraft, chatId: string | null) => void) => Promise<TurnEnd>
  readonly stop: () => void
}

export function useDescribeTurn(): DescribeTurn {
  const [running, setRunning] = useState(false)
  const [doing, setDoing] = useState<string | null>(null)
  const controller = useRef<AbortController | null>(null)

  useEffect(() => () => controller.current?.abort(), [])

  const start = useCallback<DescribeTurn['start']>(async (request, onDraft) => {
    controller.current?.abort()
    const own = new AbortController()
    controller.current = own
    let chatId = request.chatId
    let words = ''
    setRunning(true)
    setDoing(null)
    const outcome = await describeDashboard(
      request,
      {
        onChatId: (id) => {
          chatId = id
        },
        onDoing: setDoing,
        onWords: (text) => {
          words = text
        },
        onDraft: (draft) => onDraft(draft, chatId),
      },
      own.signal,
    )
    if (controller.current === own) {
      controller.current = null
      setRunning(false)
      setDoing(null)
    }
    return { outcome, chatId, words: words.trim() }
  }, [])

  const stop = useCallback(() => controller.current?.abort(), [])

  return { running, doing, start, stop }
}
