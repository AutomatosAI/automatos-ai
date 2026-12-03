'use client'

/**
 * PRD-287 §4.8 (D12, R16) — the key card's save: the shared `useAddApiKey` (`POST /api/keys`), so the card
 * refreshes every read a key changes and gets the follow-up, as every key form does.
 *
 * The key lives only in the card's own form state and the one request body. The card clears the field after a
 * save that passed (`onPassed`); after a refusal or a failed request the key stays in the field so the person can
 * correct it. The observer forgets the request (`reset`) and the shared hook drops it from the mutation cache,
 * whatever the answer. What the card keeps is the outcome: the provider's own words, and on a pass the save's
 * answer (which never carries the key).
 *
 * The card shows its result in place, so the shared hook is told to stay quiet: no toast says it a second time.
 */
import { useState } from 'react'

import type { AddKeyPayload, ApiKeyOut } from '@/components/settings/api-keys-types'
import { useAddApiKey } from '@/components/settings/use-add-api-key'
import { COULD_NOT_REACH, KEY_DID_NOT_VALIDATE, KEY_VALIDATED } from './key-card-copy'

export interface KeyCardOutcome {
  /** The key passed its check; false for a refused key, an answer with no check, or a failed request. */
  ok: boolean
  /** The provider's own words, or the card's when the answer has none. */
  message: string
  /** The save's answer when the key passed: its `auto_move` and `agents_to_move`. */
  answer: ApiKeyOut | null
}

/** What the person filled in; empty optional fields are not sent. */
export interface KeyEntry {
  provider: string
  apiKey: string
  /** The key's address, sent as `base_url` (Azure OpenAI, your own model server). */
  address?: string
  /** An organization-level Anthropic key's workspace. */
  workspaceId?: string
}

/** The body `POST /api/keys` takes, with nothing the person left empty. */
export function keyPayload({ provider, apiKey, address, workspaceId }: KeyEntry): AddKeyPayload {
  const base_url = address?.trim()
  const workspace_id = workspaceId?.trim()
  return {
    provider,
    api_key: apiKey.trim(),
    ...(base_url ? { base_url } : {}),
    ...(workspace_id ? { workspace_id } : {}),
  }
}

/**
 * The outcome of a save's answer: a pass needs the check's own "valid"; a refused key keeps the provider's words,
 * and an answer with no check is not a pass.
 */
export function outcomeOf(saved: ApiKeyOut): KeyCardOutcome {
  const validation = saved.validation
  if (!validation?.valid) {
    return { ok: false, message: validation?.message || KEY_DID_NOT_VALIDATE, answer: null }
  }
  return { ok: true, message: validation.message || KEY_VALIDATED, answer: saved }
}

export interface KeyCardSave {
  outcome: KeyCardOutcome | null
  busy: boolean
  /** Saves the entry; `onPassed` runs only when the key passed. */
  save: (entry: KeyEntry, onPassed: () => void) => void
}

export function useKeyCardSave(onPassed?: (saved: ApiKeyOut) => void): KeyCardSave {
  const [outcome, setOutcome] = useState<KeyCardOutcome | null>(null)
  // The shared hook reports every save it does not know to have failed; the card passes on only a key that passed.
  const addKey = useAddApiKey((saved) => { if (outcomeOf(saved).ok) onPassed?.(saved) }, { quiet: true })
  const save = (entry: KeyEntry, clearKey: () => void) => {
    setOutcome(null)
    addKey.mutate(keyPayload(entry), {
      onSuccess: (saved: ApiKeyOut) => {
        const next = outcomeOf(saved)
        setOutcome(next)
        if (next.ok) clearKey()
      },
      onError: (err: unknown) => {
        setOutcome({ ok: false, message: err instanceof Error && err.message ? err.message : COULD_NOT_REACH, answer: null })
      },
      onSettled: () => addKey.reset(),
    })
  }
  return { outcome, busy: addKey.isLoading, save }
}
