'use client'

/**
 * PRD-287 §4.8 (D12, R16) — the key card's save: the shared `useAddApiKey` (`POST /api/keys`), so the card
 * refreshes every read a key changes and gets the follow-up, as every key form does.
 *
 * The key lives only in the card's own form state and the one request body. The card clears the field when the
 * save answers (`onAnswered`), the observer forgets the request (`reset`), and the shared hook drops it from the
 * mutation cache. What the card keeps is the outcome: the provider's own words, and on a pass the save's answer
 * (which never carries the key).
 */
import { useState } from 'react'

import type { AddKeyPayload, ApiKeyOut } from '@/components/settings/api-keys-types'
import { useAddApiKey } from '@/components/settings/use-add-api-key'
import { COULD_NOT_REACH, KEY_DID_NOT_VALIDATE, KEY_SAVED, KEY_VALIDATED } from './key-card-copy'

export interface KeyCardOutcome {
  /** The key passed (or was saved with no check to report); false for a refused key or a failed request. */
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

/** The outcome of a save's answer: a refused key keeps the provider's words; a pass keeps the answer. */
export function outcomeOf(saved: ApiKeyOut): KeyCardOutcome {
  const validation = saved.validation
  if (validation && !validation.valid) {
    return { ok: false, message: validation.message || KEY_DID_NOT_VALIDATE, answer: null }
  }
  const message = validation ? validation.message || KEY_VALIDATED : KEY_SAVED
  return { ok: true, message, answer: saved }
}

export interface KeyCardSave {
  outcome: KeyCardOutcome | null
  busy: boolean
  /** Saves the entry; `onAnswered` runs once the save answers, whatever it says. */
  save: (entry: KeyEntry, onAnswered: () => void) => void
}

export function useKeyCardSave(onPassed?: (saved: ApiKeyOut) => void): KeyCardSave {
  const [outcome, setOutcome] = useState<KeyCardOutcome | null>(null)
  const addKey = useAddApiKey((saved) => onPassed?.(saved))
  const save = (entry: KeyEntry, onAnswered: () => void) => {
    setOutcome(null)
    addKey.mutate(keyPayload(entry), {
      onSuccess: (saved: ApiKeyOut) => setOutcome(outcomeOf(saved)),
      onError: (err: unknown) => {
        setOutcome({ ok: false, message: err instanceof Error && err.message ? err.message : COULD_NOT_REACH, answer: null })
      },
      onSettled: () => {
        onAnswered()
        addKey.reset()
      },
    })
  }
  return { outcome, busy: addKey.isLoading, save }
}
