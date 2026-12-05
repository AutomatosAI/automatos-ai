/**
 * PRD-293 US-407 — the requests that change a credential, each through the existing typed client.
 *
 * `PUT /api/credentials/{id}` replaces the whole stored value set, so a change to one field reads the stored
 * values at the moment of saving and sends them back with that one field changed. The values are held only
 * inside the call, never in a state or a cache of the screen.
 */
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { getCredential, updateCredential, type Credential, type CredentialUpdateRequest } from '@/lib/api/credentials'

import { BRIDGE_ERROR_PREFIX, BRIDGE_ERROR_UNKNOWN, EMPTY_SECRET, NAME_REQUIRED, UNSUPPORTED_FALLBACK } from './copy'
import type { CredentialWithData } from './credential-model'

/** What a person changed in the Details card: only the changed fields are present. */
export interface DetailEdits {
  readonly name?: string
  readonly description?: string
  readonly tags?: readonly string[]
  readonly data?: Readonly<Record<string, unknown>>
}

async function storedValues(id: number): Promise<Record<string, unknown>> {
  const current = (await getCredential(id)) as CredentialWithData
  return current.credential_data ?? {}
}

/** Saves one secret on its own. An empty value is never sent. */
export async function saveSecret(id: number, field: string, value: string): Promise<Credential> {
  if (value.trim() === '') throw new DraftRefusal(EMPTY_SECRET)
  const stored = await storedValues(id)
  return updateCredential(id, { credential_data: { ...stored, [field]: value } })
}

/** Saves the changed non-secret fields: only what changed is sent, with the stored values kept for the rest. */
export async function saveDetails(id: number, edits: DetailEdits): Promise<Credential> {
  if (edits.name !== undefined && edits.name.trim() === '') throw new DraftRefusal(NAME_REQUIRED)
  const stored = edits.data ? await storedValues(id) : null
  const body: CredentialUpdateRequest = {
    ...(edits.name !== undefined && { name: edits.name.trim() }),
    ...(edits.description !== undefined && { description: edits.description }),
    ...(edits.tags !== undefined && { tags: [...edits.tags] }),
    ...(stored && edits.data && { credential_data: { ...stored, ...edits.data } }),
  }
  return updateCredential(id, body)
}

/** What a save or a create says about the connection made through the integration platform. */
export interface BridgeNote {
  readonly message: string | null
  readonly installUrl: string | null
}

export function bridgeNoteOf(saved: Credential): BridgeNote | null {
  switch (saved.connection_status) {
    case 'pending_oauth':
      return saved.oauth_redirect_url ? { message: null, installUrl: saved.oauth_redirect_url } : null
    case 'unsupported':
      return { message: saved.connection_error || UNSUPPORTED_FALLBACK, installUrl: null }
    case 'bridge_error':
      return { message: `${BRIDGE_ERROR_PREFIX}${saved.connection_error || BRIDGE_ERROR_UNKNOWN}`, installUrl: null }
    default:
      return null
  }
}
