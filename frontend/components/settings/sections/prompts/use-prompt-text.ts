'use client'

/**
 * PRD-294 §4.3, §4.8 (US-206) — the opened prompt's text in the section's draft. What was read (`base`: the newest
 * draft, else the live text) and what was changed (`edits`) are kept apart; the part is dirty while the text was
 * changed or a note typed. Save as draft (or the section's Save) sends the text and the note only, as a new
 * draft: it never makes a version live. A refused text keeps the edit and keeps the server's sentence, so the
 * names it names are drawn in the error tone; Discard clears both.
 */
import { useState } from 'react'

import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { saveDraft } from '@/lib/api/system-prompts'

import { EMPTY_TEXT, TEXT_AREA } from './copy'
import { refusalSentence } from './prompt-model'
import { useRefreshPrompts } from './prompt-queries'

export const TEXT_AREA_ID = 'text'
const TEXT_PART_ID = 'prompt-text'

interface Edits {
  readonly content?: string
  readonly note?: string
}

const NO_EDITS: Edits = {}

export function usePromptText(promptId: string, base: string) {
  const [edits, setEdits] = useState<Edits>(NO_EDITS)
  const [refused, setRefused] = useState<string | null>(null)
  const refresh = useRefreshPrompts()
  const content = edits.content ?? base
  const note = edits.note ?? ''
  const dirty = edits.content !== undefined || note.trim() !== ''

  useDraftPart({
    id: TEXT_PART_ID, area: TEXT_AREA_ID, label: TEXT_AREA, dirty,
    save: async () => {
      if (!content.trim()) throw new DraftRefusal(EMPTY_TEXT)
      setRefused(null)
      try {
        await saveDraft(promptId, content, note.trim() || null)
      } catch (error) {
        setRefused(refusalSentence(error))
        throw error
      }
      await refresh()
      setEdits(NO_EDITS)
    },
    discard: () => {
      setEdits(NO_EDITS)
      setRefused(null)
    },
  })

  const setContent = (next: string) =>
    setEdits((prev) => (next === base ? { note: prev.note } : { ...prev, content: next }))
  const setNote = (next: string) => setEdits((prev) => ({ ...prev, note: next }))

  return { content, note, dirty, refused, setContent, setNote }
}

export type PromptText = ReturnType<typeof usePromptText>
