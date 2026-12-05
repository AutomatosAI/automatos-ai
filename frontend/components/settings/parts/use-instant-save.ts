'use client'

/**
 * PRD-293 §4.5, §4.7 — a save made at once, outside the section's Save: a switch, a secret's Save key or Remove,
 * a dangerous action. It runs the caller's save, then says "Saved" for a moment, or says why it was not saved.
 *
 * The line for a refusal is the server's own sentence when it answered one (a status below 500 with a message);
 * otherwise a line of ours, so a transport or server-error message never reaches the person.
 */
import { useCallback, useEffect, useRef, useState } from 'react'

import { NOT_SAVED_FALLBACK } from './parts-copy'

/** How long "Saved" shows beside the control. */
export const SAVED_SHOWN_MS = 2_000

const CLIENT_ERROR_MIN = 400
const SERVER_ERROR_MIN = 500

export type InstantSavePhase = 'idle' | 'saving' | 'saved' | 'failed'

export interface InstantSave {
  readonly phase: InstantSavePhase
  /** Why the last save was not made, in words; null unless it failed. */
  readonly refused: string | null
  /** Runs the save; true when it was made. */
  run(save: () => Promise<void>): Promise<boolean>
  /** Forgets the last result, so a control that is opened again does not show an old refusal. */
  reset(): void
}

/** The sentence for a refused save. */
function refusalLine(error: unknown): string {
  const status = (error as { status?: unknown } | null)?.status
  const message = error instanceof Error ? error.message.trim() : ''
  const answered = typeof status === 'number' && status >= CLIENT_ERROR_MIN && status < SERVER_ERROR_MIN
  return answered && message ? message : NOT_SAVED_FALLBACK
}

export function useInstantSave(): InstantSave {
  const [phase, setPhase] = useState<InstantSavePhase>('idle')
  const [refused, setRefused] = useState<string | null>(null)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)

  const stopTimer = useCallback(() => {
    if (timer.current !== null) clearTimeout(timer.current)
    timer.current = null
  }, [])
  useEffect(() => stopTimer, [stopTimer])

  const run = useCallback(async (save: () => Promise<void>) => {
    stopTimer()
    setPhase('saving')
    setRefused(null)
    try {
      await save()
    } catch (error) {
      console.error('[settings] a save made at once was not made', error)
      setPhase('failed')
      setRefused(refusalLine(error))
      return false
    }
    setPhase('saved')
    timer.current = setTimeout(() => setPhase('idle'), SAVED_SHOWN_MS)
    return true
  }, [stopTimer])

  const reset = useCallback(() => {
    stopTimer()
    setPhase('idle')
    setRefused(null)
  }, [stopTimer])

  return { phase, refused, run, reset }
}
