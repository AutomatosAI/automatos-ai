'use client'

/**
 * The form that adds a workspace key for one provider, which the model popup's "Add a key" names
 * (PRD-287 §4.4). Settings → Models saves its keys on the provider's own card instead.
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
import { useEffect, useId, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import { toast } from 'sonner'
import { Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { DialogFooter } from '@/components/ui/dialog'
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
import { ApiKeyField, DisplayNameField, ProviderKeyFields } from './api-key-fields'
import type { AddKeyPayload, ApiKeyOut } from './api-keys-types'
import { KeyFollowUp } from './models/agents/key-follow-up'
import { useKeyFollowUp } from './models/agents/use-key-follow-up'
import { useAddApiKey } from './use-add-api-key'

export interface ApiKeyFormProps {
  /** The provider the key is for, chosen for the person (the model popup's closed group). */
  fixedProvider: string
  /** Drawn at the top of the form (the dialog's title). */
  header?: ReactNode
  /** A key was saved and did not fail its check. */
  onSaved: (saved: ApiKeyOut) => void
  onCancel: () => void
  /** Whether something is typed and not saved; false again when the form goes. Must keep its identity. */
  onTyped?: (holds: boolean) => void
}

const ADD_KEY_LABEL = 'Add Key'

export function ApiKeyForm({ fixedProvider: provider, header, onSaved, onCancel, onTyped }: ApiKeyFormProps) {
  const ids = useId()
  const registry = useProviderRegistry()
  const [apiKey, setApiKey] = useState('')
  const [displayName, setDisplayName] = useState('')
  const [endpoint, setEndpoint] = useState('')
  const [workspaceId, setWorkspaceId] = useState('')
  const typed = [apiKey, displayName, endpoint, workspaceId].some((value) => value.trim() !== '')
  useEffect(() => {
    onTyped?.(typed)
    return () => onTyped?.(false)
  }, [onTyped, typed])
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
    addKey.mutate(payload)
  }
  const busy = addKey.isLoading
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
        <ApiKeyField
          id={`${ids}-api-key`}
          optional={keyOptional}
          placeholder={keyPlaceholder(registry, provider)}
          value={apiKey}
          onChange={setApiKey}
          notes={providerNotes(registry, provider)}
        />
        <ProviderKeyFields
          endpointId={`${ids}-endpoint`}
          workspaceIdId={`${ids}-workspace-id`}
          endpointHint={endpointHint}
          endpointLabel={endpointLabel(registry, provider)}
          endpointType={endpointInputType(registry, provider)}
          endpointOptional={endpointIsOptional(registry, provider)}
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
          {ADD_KEY_LABEL}
        </Button>
      </DialogFooter>
    </form>
  )
}
