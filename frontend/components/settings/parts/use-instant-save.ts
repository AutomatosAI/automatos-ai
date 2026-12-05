'use client'

/**
 * PRD-293 §4.5, §4.7 — a save made at once, outside the section's Save: a switch, a secret's Save key or Remove,
 * a dangerous action. It runs the caller's save, then says "Saved" for a moment, or says why it was not saved.
 *
 * The line for a refusal is a sentence meant for the person when there is one: the section's own (a `DraftRefusal`
 * thrown by its save), or the server's (a status below 500 with a message, or a coded refusal `{code, detail}` at
 * any status). Otherwise it is the words the caller gave for that action, or a line of ours, so a transport or
 * server-error message never reaches the person.
 */
import { useCallback, useEffect, useRef, useState } from 'react'

import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import type { ApiHttpError } from '@/lib/api-client'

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
  /**
   * Runs the save; true when it was made. `ownWords` is the section's sentence for this action, said when the
   * failure carries none meant for the person.
   */
  run(save: () => Promise<void>, ownWords?: string): Promise<boolean>
  /** Forgets the last result, so a control that is opened again does not show an old refusal. */
  reset(): void
}

/** A field of a JSON body; undefined when the body is not an object. */
function fieldOf(body: unknown, field: 'code' | 'detail'): unknown {
  return body !== null && typeof body === 'object' ? (body as Record<string, unknown>)[field] : undefined
}

/** The text of a field of a JSON body, trimmed; empty when it is not text. */
function textField(body: unknown, field: 'code' | 'detail'): string {
  const value = fieldOf(body, field)
  return typeof value === 'string' ? value.trim() : ''
}

/**
 * The sentence a failure carries for the person, or null when it carries none. A 4xx whose `detail` is a
 * structure, not a sentence, carries none (its message is that structure as JSON).
 */
function sentenceOf(error: unknown): string | null {
  if (error instanceof DraftRefusal) return error.message.trim() || null
  if (!(error instanceof Error)) return null
  const { status, body } = error as ApiHttpError
  if (typeof status !== 'number') return null
  const detail = textField(body, 'detail')
  if (status >= CLIENT_ERROR_MIN && status < SERVER_ERROR_MIN) {
    const structured = fieldOf(body, 'detail') !== undefined && !detail
    return structured ? null : error.message.trim() || null
  }
  return textField(body, 'code') && detail ? detail : null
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

  const run = useCallback(async (save: () => Promise<void>, ownWords?: string) => {
    stopTimer()
    setPhase('saving')
    setRefused(null)
    try {
      await save()
    } catch (error) {
      console.error('[settings] a save made at once was not made', error)
      setPhase('failed')
      setRefused(sentenceOf(error) ?? ownWords ?? NOT_SAVED_FALLBACK)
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
