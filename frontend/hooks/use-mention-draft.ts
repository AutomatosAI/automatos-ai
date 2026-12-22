'use client'

/**
 * PRD-289 Wave 1 (US-108, D4) — the composer's draft: its text and the members picked from the `@` list. Every edit
 * drops a picked member whose `@Name` is no longer in the text, so the mentions sent always match the names in it
 * (lib/rooms/mentions.ts). The list is open while the caret is in an `@query` and someone matches it.
 */
import { useCallback, useMemo, useRef, useState } from 'react'
import {
  EMPTY_DRAFT,
  appendMention,
  insertMention,
  mentionCandidates,
  mentionQueryAt,
  presentMentions,
  type MentionDraft,
  type MentionQuery,
} from '@/lib/rooms/mentions'
import type { MentionRef, RoomCandidate } from '@/lib/rooms/types'

export interface MentionDraftInput {
  readonly members: readonly RoomCandidate[]
  /** Agents are offered only to someone who may run them. */
  readonly agents: boolean
  readonly self: MentionRef | null
}

export interface MentionDraftHandle {
  readonly draft: MentionDraft
  readonly options: readonly RoomCandidate[]
  readonly active: number
  /** After a typed edit: the new text and where the caret is. */
  readonly edit: (text: string, caret: number) => void
  /** Pick a member for the open `@query`; answers where the caret goes, or null when no list is open. */
  readonly pick: (member: RoomCandidate) => number | null
  /** Programmatically insert a member mention without an open `@query`; answers where the caret goes. */
  readonly addMention: (member: RoomCandidate) => number
  readonly move: (step: 1 | -1) => void
  readonly close: () => void
  /** Put a draft in place (cleared after a send, given back when the send failed). */
  readonly replace: (draft: MentionDraft) => void
}

export function useMentionDraft({ members, agents, self }: MentionDraftInput): MentionDraftHandle {
  const [draft, setDraft] = useState<MentionDraft>(EMPTY_DRAFT)
  const [query, setQuery] = useState<MentionQuery | null>(null)
  const [active, setActive] = useState(0)
  const draftRef = useRef(draft)
  draftRef.current = draft

  const options = useMemo(
    () => (query ? mentionCandidates(members, query.query, { agents, self }) : []),
    [members, query, agents, self],
  )

  const edit = useCallback((text: string, caret: number) => {
    const next: MentionDraft = { text, mentions: presentMentions({ text, mentions: draftRef.current.mentions }) }
    draftRef.current = next
    setDraft(next)
    setQuery(mentionQueryAt(text, caret))
    setActive(0)
  }, [])

  const pick = useCallback((member: RoomCandidate): number | null => {
    if (!query) return null
    const inserted = insertMention(draftRef.current, query, member)
    draftRef.current = inserted.draft
    setDraft(inserted.draft)
    setQuery(null)
    setActive(0)
    return inserted.caret
  }, [query])

  const addMention = useCallback((member: RoomCandidate): number => {
    const inserted = appendMention(draftRef.current, member)
    draftRef.current = inserted.draft
    setDraft(inserted.draft)
    setQuery(null)
    setActive(0)
    return inserted.caret
  }, [])

  const move = useCallback((step: 1 | -1) => {
    setActive((index) => (options.length === 0 ? 0 : (index + step + options.length) % options.length))
  }, [options.length])

  const close = useCallback(() => setQuery(null), [])

  const replace = useCallback((next: MentionDraft) => {
    draftRef.current = next
    setDraft(next)
    setQuery(null)
    setActive(0)
  }, [])

  return { draft, options, active: Math.min(active, Math.max(0, options.length - 1)), edit, pick, addMention, move, close, replace }
}
