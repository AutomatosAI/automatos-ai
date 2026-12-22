'use client'

/**
 * PRD-306 — one interview card's state: the step the person is on, what they have filled in, and the submit. A submit
 * that locks the card shows it answered at once, then sends the follow-up as the person's own message; when that could
 * not go out (`send` answers false: a turn is running) it is kept to be sent again. A 409 shows the answers that were
 * there first and sends nothing.
 */
import { useCallback, useState } from 'react'
import { interviewKey, NOT_STARTED, useGrillMeStore } from '@/lib/chat/grill-me-store'
import { answersOf, draftOf, type QuestionDraft } from '@/lib/chat/grill-me-draft'
import { submitInterview } from '@/lib/chat/interviews'
import type { TurnGrillMeCard } from '@/types'

/** Sends the follow-up as the person's own message; false when nothing was sent. */
export type SendFollowUp = (text: string) => unknown

export interface GrillMeCardOptions {
  readonly send?: SendFollowUp
  readonly onStale?: () => void
}

async function wentOut(send: SendFollowUp | undefined, text: string): Promise<boolean> {
  if (!send) return false
  try {
    return (await send(text)) !== false
  } catch {
    return false   // shown under the card, with a button to send it again
  }
}

export function useGrillMeCard(asked: TurnGrillMeCard, { send, onStale }: GrillMeCardOptions) {
  const key = interviewKey(asked)
  const held = useGrillMeStore((state) => state.answered[key])
  const hold = useGrillMeStore((state) => state.hold)
  const fill = useGrillMeStore((state) => state.fill)
  const { draft, step } = useGrillMeStore((state) => state.opened[key] ?? NOT_STARTED)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const card = asked.locked ? asked : held?.card ?? asked

  const change = useCallback((questionId: string, next: (held: QuestionDraft) => QuestionDraft) => {
    setError(null)
    fill(key, (opened) => ({ ...opened, draft: { ...opened.draft, [questionId]: next(draftOf(opened.draft, questionId)) } }))
  }, [fill, key])
  const setStep = useCallback((to: number) => fill(key, (opened) => ({ ...opened, step: to })), [fill, key])

  const submit = useCallback(async () => {
    setBusy(true)
    setError(null)
    const outcome = await submitInterview(asked, answersOf(asked.questions, draft))
    setBusy(false)
    if (outcome.kind === 'failed') return setError(outcome.message)
    if (outcome.kind === 'taken') {
      hold({ card: outcome.card, unsent: null, note: null })
      return onStale?.()
    }
    const { card: locked, followUp, note } = outcome
    hold({ card: locked, unsent: null, note })
    if (!(await wentOut(send, followUp))) hold({ card: locked, unsent: followUp, note })
  }, [asked, draft, hold, onStale, send])

  const unsent = held?.unsent ?? null
  const sendAgain = useCallback(async () => {
    if (!held || unsent === null) return
    hold({ ...held, unsent: null })
    if (!(await wentOut(send, unsent))) hold({ ...held, unsent })
  }, [held, hold, send, unsent])

  return { card, draft, step, setStep, busy, error, change, submit, unsent, sendAgain, note: held?.note ?? null }
}
