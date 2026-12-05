'use client'

/**
 * PRD-293 US-407, §4.5 — the opened credential's Details card in the section's draft: what was read (`saved`) and
 * what was changed (`edits`) are kept apart, `dirty` is "something was changed", Save sends only the changed
 * fields and clears the edits when it worked, Discard clears them. A secret never takes part: it is saved alone.
 */
import { useState } from 'react'

import { useDraftPart } from '@/components/shared/page/draft/draft-registry'

import { saveDetails, bridgeNoteOf, type BridgeNote, type DetailEdits } from './credential-commands'
import { tagsOf, type CredentialRow } from './credential-model'
import { useRefreshCredentials, type CredentialDetail } from './use-credentials'

export const DETAILS_AREA_ID = 'details'
export const DETAILS_PART_ID = 'credential-details'

type MetaKey = 'name' | 'description' | 'tags'

interface Edits {
  readonly meta: Readonly<Partial<Record<MetaKey, string>>>
  readonly data: Readonly<Record<string, unknown>>
}

const NO_EDITS: Edits = { meta: {}, data: {} }

function withoutKey<T extends Record<string, unknown>>(from: Readonly<T>, key: string): T {
  return Object.fromEntries(Object.entries(from).filter(([name]) => name !== key)) as T
}

export function savedMeta(row: CredentialRow): Record<MetaKey, string> {
  return { name: row.name, description: row.description ?? '', tags: row.tags.join(', ') }
}

function detailEditsOf(edits: Edits): DetailEdits {
  const { name, description, tags } = edits.meta
  return {
    ...(name !== undefined && { name }),
    ...(description !== undefined && { description }),
    ...(tags !== undefined && { tags: tagsOf(tags) }),
    ...(Object.keys(edits.data).length > 0 && { data: edits.data }),
  }
}

export function useCredentialEdits(row: CredentialRow, detail: CredentialDetail) {
  const [edits, setEdits] = useState<Edits>(NO_EDITS)
  const [note, setNote] = useState<BridgeNote | null>(null)
  const refresh = useRefreshCredentials()
  const saved = savedMeta(row)
  const dirty = Object.keys(edits.meta).length > 0 || Object.keys(edits.data).length > 0

  useDraftPart({
    id: DETAILS_PART_ID, area: DETAILS_AREA_ID, label: 'Details', dirty,
    save: async () => {
      const answer = await saveDetails(row.id, detailEditsOf(edits))
      setNote(bridgeNoteOf(answer))
      setEdits(NO_EDITS)
      await refresh()
    },
    discard: () => setEdits(NO_EDITS),
  })

  const setMeta = (key: MetaKey, next: string) =>
    setEdits((prev) => ({ ...prev, meta: next === saved[key] ? withoutKey(prev.meta, key) : { ...prev.meta, [key]: next } }))
  const setData = (name: string, next: unknown) =>
    setEdits((prev) => ({ ...prev, data: next === (detail.values[name] ?? '') ? withoutKey(prev.data, name) : { ...prev.data, [name]: next } }))

  return {
    dirty, note,
    meta: { ...saved, ...edits.meta },
    data: { ...detail.values, ...edits.data },
    setMeta, setData,
  }
}

export type CredentialEdits = ReturnType<typeof useCredentialEdits>
