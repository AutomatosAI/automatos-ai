'use client'

/**
 * PRD-294 §4.3, §4.8 (US-206) — the opened prompt's text in the section's draft. What was read (`base`: the newest
 * draft, else the live text) and what was changed (`edits`) are kept apart; the part is dirty while the text was
 * changed or a note typed. Save as draft (or the section's Save) sends the text and the note only, as a new
 * draft: it never makes a version live. A refused text keeps the edit and keeps the server's sentence, so the
 * names it names are drawn in the error tone; Discard clears both.
 *
 * A saved draft is kept (`saved`) until the versions read has it: while the versions are read
 * again, or when that read failed, the text shown is the one saved, never an older one, and `behind` says that
 * the versions on screen do not have it yet, so nothing may test it or make it live. Once they have it, it is let go:
 * a draft deleted after that is gone from the versions for good, and the text goes back to what they hold.
 */
import { useEffect, useState } from 'react'

import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { editsSinceSave } from '@/components/settings/parts/edits-since-save'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { saveDraft, type PromptVersion } from '@/lib/api/system-prompts'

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

/**
 * @param read The text read: the newest draft's, else the live one's.
 * @param versions The versions read, newest first.
 * @param startWith Words typed elsewhere and not saved yet, which the text starts with as an unsaved edit; null: none.
 */
export function usePromptText(promptId: string, read: string, versions: readonly PromptVersion[], startWith: string | null = null) {
  const [edits, setEdits] = useState<Edits>(() => (startWith === null || startWith === read ? NO_EDITS : { content: startWith }))
  const [refused, setRefused] = useState<string | null>(null)
  const [saved, setSaved] = useState<PromptVersion | null>(null)
  const refresh = useRefreshPrompts()
  const behind = saved !== null && !versions.some((version) => version.id === saved.id)
  useEffect(() => {
    if (saved !== null && !behind) setSaved(null)
  }, [saved, behind])
  const base = behind && saved ? saved.content : read
  const content = edits.content ?? base
  const note = edits.note ?? ''
  const dirty = edits.content !== undefined || note.trim() !== ''

  useDraftPart({
    id: TEXT_PART_ID, area: TEXT_AREA_ID, label: TEXT_AREA, dirty,
    save: async () => {
      if (!content.trim()) throw new DraftRefusal(EMPTY_TEXT)
      setRefused(null)
      const sent = edits
      let version: PromptVersion
      try {
        version = await saveDraft(promptId, content, note.trim() || null)
      } catch (error) {
        setRefused(refusalSentence(error))
        throw error
      }
      setSaved(version)
      setEdits((now) => editsSinceSave(now, sent))
      await refresh()
    },
    discard: () => {
      setEdits(NO_EDITS)
      setRefused(null)
    },
  })

  const setContent = (next: string) =>
    setEdits((prev) => (next === base ? { note: prev.note } : { ...prev, content: next }))
  const setNote = (next: string) => setEdits((prev) => ({ ...prev, note: next }))

  return { content, note, dirty, refused, behind, setContent, setNote }
}

export type PromptText = ReturnType<typeof usePromptText>
