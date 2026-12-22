/**
 * PRD-293 US-407 / PRD-309 D3 — the requests that change a credential, each through the existing typed client,
 * sent through the step-up `update` the caller holds (`useCredentialRequests`).
 *
 * `PUT /api/credentials/{id}` performs server-side partial merge preserving untouched secret fields, so the
 * browser never fetches or echoes stored secrets.
 */
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import type { Credential, CredentialUpdateRequest } from '@/lib/api/credentials'

import { BRIDGE_ERROR_PREFIX, BRIDGE_ERROR_UNKNOWN, EMPTY_SECRET, NAME_REQUIRED, UNSUPPORTED_FALLBACK } from './copy'
import type { UpdateCredential } from '@/components/shared/credentials/use-credential-requests'

/** What a person changed in the Details card: only the changed fields are present. */
export interface DetailEdits {
  readonly name?: string
  readonly description?: string
  readonly tags?: readonly string[]
  readonly data?: Readonly<Record<string, unknown>>
  readonly externalSourceConfig?: Readonly<Record<string, unknown>>
}

/** Saves one secret on its own via server-side partial merge. An empty value is never sent. */
export async function saveSecret(update: UpdateCredential, id: number, field: string, value: string): Promise<Credential> {
  if (value.trim() === '') throw new DraftRefusal(EMPTY_SECRET)
  return update(id, { credential_data: { [field]: value } })
}

/** Saves the changed non-secret fields via server-side partial merge (untouched secrets stay on the server). */
export async function saveDetails(update: UpdateCredential, id: number, edits: DetailEdits): Promise<Credential> {
  if (edits.name !== undefined && edits.name.trim() === '') throw new DraftRefusal(NAME_REQUIRED)
  const body: CredentialUpdateRequest = {
    ...(edits.name !== undefined && { name: edits.name.trim() }),
    ...(edits.description !== undefined && { description: edits.description }),
    ...(edits.tags !== undefined && { tags: [...edits.tags] }),
    ...(edits.externalSourceConfig
      ? { external_source_config: { ...edits.externalSourceConfig } }
      : edits.data && { credential_data: { ...edits.data } }),
  }
  return update(id, body)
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
