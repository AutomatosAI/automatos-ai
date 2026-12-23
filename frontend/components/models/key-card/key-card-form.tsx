'use client'

/**
 * PRD-287 §4.8 (D12) — the key card's masked entry, from the shared key form's fields (`settings/api-key-fields`):
 * the key (a password field, autocomplete off, with the provider's notes), the address where the provider's key is
 * saved with one (Azure OpenAI, your own model server: the registry's hint, or the chat part's `needs_address`), an
 * organization-level Anthropic key's workspace, and one button.
 *
 * The key lives only in this component's state. It is handed to the save once and cleared after a save that passed;
 * after a refusal or a failed request it stays in the field so the person can correct it. Nothing else holds it.
 */
import { useId, useState } from 'react'
import type { FormEvent } from 'react'
import { Loader2 } from 'lucide-react'

import { ApiKeyField, ProviderKeyFields } from '@/components/settings/api-key-fields'
import { Button } from '@/components/ui/button'
import {
  endpointInputType,
  endpointIsOptional,
  endpointLabel,
  endpointNote,
  endpointPlaceholder,
  keyIsOptional,
  keyPlaceholder,
  providerNotes,
  useProviderRegistry,
  workspaceIdPlaceholder,
} from '@/hooks/use-provider-registry'
import { ADDRESS_HINT, VALIDATING, connectLabel } from './key-card-copy'
import type { KeyEntry } from './use-key-card-save'

export interface KeyCardFormProps {
  /** The provider the key is for (the one the card was given, or the one the person picked). */
  provider: string
  /** The provider's name on the button; null reads "Connect key". */
  buttonLabel: string | null
  /** The provider's key is saved with an address, even where the registry has no hint for it. */
  needsAddress: boolean
  busy: boolean
  onSave: (entry: KeyEntry, onPassed: () => void) => void
  /** The test-id prefix of the card. */
  testIdPrefix: string
}

export function KeyCardForm({ provider, buttonLabel, needsAddress, busy, onSave, testIdPrefix }: KeyCardFormProps) {
  const ids = useId()
  const registry = useProviderRegistry()
  const [apiKey, setApiKey] = useState('')
  const [address, setAddress] = useState('')
  const [workspaceId, setWorkspaceId] = useState('')
  const keyOptional = keyIsOptional(registry, provider)
  const addressHint = endpointPlaceholder(registry, provider) ?? (needsAddress ? ADDRESS_HINT : null)
  const workspaceHint = workspaceIdPlaceholder(registry, provider)
  const ready = !busy && (keyOptional || apiKey.trim() !== '')

  function handleSubmit(e: FormEvent) {
    e.preventDefault()
    // A card drawn inside a page's own form must not submit that form.
    e.stopPropagation()
    if (!ready) return
    const entry: KeyEntry = {
      provider,
      apiKey,
      address: addressHint ? address : undefined,
      workspaceId: workspaceHint ? workspaceId : undefined,
    }
    onSave(entry, () => setApiKey(''))
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-2" data-testid={`${testIdPrefix}-form`}>
      <ApiKeyField
        id={`${ids}-key`}
        testId={`${testIdPrefix}-key-input`}
        optional={keyOptional}
        placeholder={keyPlaceholder(registry, provider)}
        value={apiKey}
        onChange={setApiKey}
        notes={providerNotes(registry, provider)}
      />
      <ProviderKeyFields
        endpointId={`${ids}-address`}
        workspaceIdId={`${ids}-workspace`}
        endpointHint={addressHint}
        endpointLabel={endpointLabel(registry, provider)}
        endpointType={endpointInputType(registry, provider)}
        endpointOptional={endpointIsOptional(registry, provider)}
        endpointNote={endpointNote(registry, provider)}
        endpoint={address}
        onEndpointChange={setAddress}
        workspaceHint={workspaceHint}
        workspaceId={workspaceId}
        onWorkspaceIdChange={setWorkspaceId}
      />
      <Button type="submit" size="sm" disabled={!ready} data-testid={`${testIdPrefix}-connect`} className="w-full">
        {busy ? (
          <>
            <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            {VALIDATING}
          </>
        ) : (
          connectLabel(buttonLabel)
        )}
      </Button>
    </form>
  )
}
