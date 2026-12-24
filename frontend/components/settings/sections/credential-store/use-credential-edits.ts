'use client'

/**
 * PRD-293 US-407, §4.5 — the opened credential's Details card in the section's draft: what was read (`saved`) and
 * what was changed (`edits`) are kept apart, `dirty` is "something was changed", Save refuses by name an empty
 * required field and an emptied number that cannot be stored empty, sends only the changed fields and clears the
 * edits when it worked, Discard clears them. A secret never takes part: it is saved alone.
 */
import { useState } from 'react'

import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { editsSinceSave } from '@/components/settings/parts/edits-since-save'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'

import { missingFields } from './copy'
import { saveDetails, bridgeNoteOf, type BridgeNote, type DetailEdits } from './credential-commands'
import { emptiedWithNoDefault, emptyRequiredFields, tagsOf, withEmptiedAsDefault, type CredentialRow } from './credential-model'
import { useCredentialRequests } from '@/components/shared/credentials/use-credential-requests'
import { withOverride } from './field-overrides'
import { useRefreshCredentials, type CredentialDetail } from './use-credentials'

export const DETAILS_AREA_ID = 'details'
export const DETAILS_PART_ID = 'credential-details'

type MetaKey = 'name' | 'description' | 'tags'

function cannotBeEmpty(names: readonly string[]): string {
  return `Enter a number. These fields cannot be saved empty: ${names.join(', ')}.`
}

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

function detailEditsOf(edits: Edits, detail: CredentialDetail): DetailEdits {
  const { name, description, tags } = edits.meta
  const hasData = Object.keys(edits.data).length > 0
  const data = withEmptiedAsDefault(detail.type.schema_definition, edits.data)
  return {
    ...(name !== undefined && { name }),
    ...(description !== undefined && { description }),
    ...(tags !== undefined && { tags: tagsOf(tags) }),
    ...(hasData && !isStoredHere(detail)
      ? {
          externalSourceConfig: {
            ...(detail.externalSourceConfig ?? {}),
            plain_fields: { ...detail.values, ...data },
          },
        }
      : hasData && { data }),
  }
}

function isStoredHere(detail: CredentialDetail): boolean {
  return detail.sourceKind === 'internal_encrypted'
}

/** Refuses a change to the type's fields that empties one that cannot be saved empty, naming the fields. */
function checkEmptied(detail: CredentialDetail, data: Readonly<Record<string, unknown>>): void {
  if (Object.keys(data).length === 0) return
  const fields = detail.type.schema_definition
  const namesOf = (found: typeof fields) => found.map((field) => withOverride(detail.type.name, field).displayName)
  const missing = emptyRequiredFields(fields, { ...detail.values, ...data })
  if (missing.length > 0) throw new DraftRefusal(missingFields(namesOf(missing)))
  const emptied = isStoredHere(detail) ? emptiedWithNoDefault(fields, data) : []
  if (emptied.length > 0) throw new DraftRefusal(cannotBeEmpty(namesOf(emptied)))
}

export function useCredentialEdits(row: CredentialRow, detail: CredentialDetail) {
  const [edits, setEdits] = useState<Edits>(NO_EDITS)
  const [note, setNote] = useState<BridgeNote | null>(null)
  const refresh = useRefreshCredentials()
  const { update } = useCredentialRequests()
  const saved = savedMeta(row)
  const dirty = Object.keys(edits.meta).length > 0 || Object.keys(edits.data).length > 0

  useDraftPart({
    id: DETAILS_PART_ID, area: DETAILS_AREA_ID, label: 'Details', dirty,
    save: async () => {
      checkEmptied(detail, edits.data)
      const sent = edits
      const answer = await saveDetails(update, row.id, detailEditsOf(sent, detail))
      setNote(bridgeNoteOf(answer))
      setEdits((now) => ({ meta: editsSinceSave(now.meta, sent.meta), data: editsSinceSave(now.data, sent.data) }))
      await refresh()
    },
    discard: () => setEdits(NO_EDITS),
  })

  const setMeta = (key: MetaKey, next: string) =>
    setEdits((prev) => ({ ...prev, meta: next === saved[key] ? withoutKey(prev.meta, key) : { ...prev.meta, [key]: next } }))
  const setData = (name: string, next: unknown) =>
    setEdits((prev) => ({ ...prev, data: (next ?? '') === (detail.values[name] ?? '') ? withoutKey(prev.data, name) : { ...prev.data, [name]: next } }))

  return {
    dirty, note,
    meta: { ...saved, ...edits.meta },
    data: { ...detail.values, ...edits.data },
    setMeta, setData,
  }
}

export type CredentialEdits = ReturnType<typeof useCredentialEdits>
