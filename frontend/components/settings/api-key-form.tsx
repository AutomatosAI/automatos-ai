'use client'

/**
 * The form that adds a workspace key: Settings' Add API Key dialog draws it, and so does the model
 * popup's "Add a key" (PRD-287 §4.4), which names the provider so no provider select is drawn.
 *
 * Fields come from the provider registry: the key ("optional" where the provider's key may be
 * empty, PRD-285), an endpoint or an address where the provider's key carries one (Azure #873,
 * your own model server), a workspace ID where it may name one (an organization-level Anthropic
 * key), and a display name. Saving is `useAddApiKey`: `onSaved` runs only for a key that did not
 * fail its check. Its state lives here, so a form that unmounts starts empty next time.
 *
 * A key that passed answers what it did (PRD-287 R16): Auto moved, or why it still needs a model, and the
 * agents that still cannot run. When there is any of that, the form shows it (`KeyFollowUp`, with "Move them
 * too") in its place, and `onSaved` runs on "Done"; otherwise `onSaved` runs at once, as before.
 */
import { useId, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import { toast } from 'sonner'
import { Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { DialogFooter } from '@/components/ui/dialog'
import {
  endpointLabel,
  endpointNote,
  endpointPlaceholder,
  keyIsOptional,
  keyPlaceholder,
  providerNotes,
  useProviderRegistry,
  workspaceIdPlaceholder,
} from '@/hooks/use-provider-registry'
import { ApiKeyField, DisplayNameField, ProviderKeyFields, ProviderSelect } from './api-key-fields'
import type { AddKeyPayload, ApiKeyOut, ProviderOption } from './api-keys-types'
import { KeyFollowUp } from './models/agents/key-follow-up'
import { useKeyFollowUp } from './models/agents/use-key-follow-up'
import { useAddApiKey } from './use-add-api-key'

export interface ApiKeyFormProps {
  /** The providers to choose from; not drawn when `fixedProvider` names one. */
  providers?: ProviderOption[]
  /** The provider the key is for, chosen for the person (the model popup's closed group). */
  fixedProvider?: string
  /** The endpoint or address the field starts with (Replace's old key's own), which the person may change. */
  initialEndpoint?: string
  /** Drawn at the top of the form (the dialog's title). */
  header?: ReactNode
  /** A key was saved and did not fail its check. */
  onSaved: (saved: ApiKeyOut) => void
  onCancel: () => void
  /**
   * Settings → Models' Replace (PRD-287 §4.5): the filled-in key goes here instead of being saved as a new
   * key, with what the submit button says and whether it is busy. `onSaved` is then not called by the form.
   */
  submit?: { onKey: (payload: AddKeyPayload) => void; label: string; busy: boolean }
}

const NO_PROVIDERS: ProviderOption[] = []
const ADD_KEY_LABEL = 'Add Key'

export function ApiKeyForm({ providers = NO_PROVIDERS, fixedProvider, initialEndpoint = '', header, onSaved, onCancel, submit }: ApiKeyFormProps) {
  const ids = useId()
  const registry = useProviderRegistry()
  const [chosenProvider, setProvider] = useState('')
  const [apiKey, setApiKey] = useState('')
  const [displayName, setDisplayName] = useState('')
  const [endpoint, setEndpoint] = useState(initialEndpoint)
  const [workspaceId, setWorkspaceId] = useState('')
  const provider = fixedProvider ?? chosenProvider
  const endpointHint = endpointPlaceholder(registry, provider)
  const workspaceHint = workspaceIdPlaceholder(registry, provider)
  // PRD-285: your own model server may need no key; its address field is "Address".
  const keyOptional = keyIsOptional(registry, provider)
  const followUp = useKeyFollowUp<ApiKeyOut>()
  const addKey = useAddApiKey((saved) => {
    if (!followUp.offer(saved)) onSaved(saved)
  })

  function handleSubmit(e: FormEvent) {
    e.preventDefault()
    // The model popup draws this form in a portal inside a page's own form (an agent's); a submit
    // must not reach that form through React's tree.
    e.stopPropagation()
    if (!provider || (!apiKey && !keyOptional)) {
      toast.error('Provider and API key are required')
      return
    }
    const base_url = endpointHint && endpoint.trim() ? endpoint.trim() : undefined
    const workspace_id = workspaceHint && workspaceId.trim() ? workspaceId.trim() : undefined
    const payload: AddKeyPayload = { provider, api_key: apiKey, display_name: displayName, base_url, workspace_id }
    if (submit) submit.onKey(payload)
    else addKey.mutate(payload)
  }
  const busy = submit ? submit.busy : addKey.isLoading
  const shown = followUp.shown
  if (shown) {
    return (
      <div>
        {header}
        <div className="py-4">
          <KeyFollowUp answer={shown} onDone={() => onSaved(shown)} />
        </div>
      </div>
    )
  }

  return (
    <form onSubmit={handleSubmit}>
      {header}
      <div className="space-y-4 py-4">
        {!fixedProvider && (
          <ProviderSelect id={`${ids}-provider`} providers={providers} value={chosenProvider} onChange={setProvider} />
        )}
        <ApiKeyField
          id={`${ids}-api-key`}
          optional={keyOptional}
          placeholder={provider ? keyPlaceholder(registry, provider) : 'sk-...'}
          value={apiKey}
          onChange={setApiKey}
          notes={providerNotes(registry, provider)}
        />
        <ProviderKeyFields
          endpointId={`${ids}-endpoint`}
          workspaceIdId={`${ids}-workspace-id`}
          endpointHint={endpointHint}
          endpointLabel={endpointLabel(registry, provider)}
          endpointNote={endpointNote(registry, provider)}
          endpoint={endpoint}
          onEndpointChange={setEndpoint}
          workspaceHint={workspaceHint}
          workspaceId={workspaceId}
          onWorkspaceIdChange={setWorkspaceId}
        />
        <DisplayNameField id={`${ids}-display-name`} value={displayName} onChange={setDisplayName} />
      </div>
      <DialogFooter>
        <Button type="button" variant="outline" onClick={onCancel}>
          Cancel
        </Button>
        <Button type="submit" disabled={busy}>
          {busy && <Loader2 className="h-4 w-4 mr-2 animate-spin" />}
          {submit?.label ?? ADD_KEY_LABEL}
        </Button>
      </DialogFooter>
    </form>
  )
}
