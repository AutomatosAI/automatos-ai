'use client'

/**
 * PRD-293 US-405 — the fields a provider's key carries beside itself, drawn under the key: Azure's endpoint or
 * your own server's address, and the workspace an organization-level key bills. Each is sent with the key when
 * it is saved, never with the section's Save. Your own server's address has its own Save address, for a server
 * that needs no key; a key typed above it goes with it.
 */
import {
  endpointInputType, endpointIsOptional, endpointLabel, endpointNote, endpointPlaceholder, workspaceIdPlaceholder,
} from '@/hooks/use-provider-registry'
import type { ProviderRegistry } from '@/hooks/use-provider-registry'
import { WORKSPACE_ID_HELP, WORKSPACE_ID_LABEL } from './copy'
import { KeyFieldRow } from './key-rows'
import type { KeyExtras } from './use-key-writes'

interface Typed {
  readonly address: string
  readonly workspaceId: string
}

/** What the key carries, from what was typed; only the fields this provider's key takes, never an empty one. */
export function carriedExtras(registry: ProviderRegistry, provider: string, typed: Typed): KeyExtras {
  const address = endpointPlaceholder(registry, provider) !== null ? typed.address.trim() : ''
  const workspace = workspaceIdPlaceholder(registry, provider) !== null ? typed.workspaceId.trim() : ''
  return {
    ...(address ? { base_url: address } : {}),
    ...(workspace ? { workspace_id: workspace } : {}),
  }
}

export interface CarriedFieldsProps extends Typed {
  readonly registry: ProviderRegistry
  readonly provider: string
  /** Why the fields cannot be changed here; null when they can. */
  readonly lockedReason: string | null
  readonly onAddress: (next: string) => void
  readonly onWorkspaceId: (next: string) => void
  readonly onSaveAddress?: () => Promise<void>
}

export function CarriedFields(props: CarriedFieldsProps) {
  const { registry, provider, lockedReason } = props
  const addressPlaceholder = endpointPlaceholder(registry, provider)
  const workspacePlaceholder = workspaceIdPlaceholder(registry, provider)
  return (
    <>
      {addressPlaceholder !== null && (
        <KeyFieldRow
          label={endpointLabel(registry, provider)} help={endpointNote(registry, provider)} placeholder={addressPlaceholder}
          inputType={endpointInputType(registry, provider)} optional={endpointIsOptional(registry, provider)}
          value={props.address} onChange={props.onAddress} lockedReason={lockedReason}
          onSave={props.onSaveAddress} testId="key-address-field"
        />
      )}
      {workspacePlaceholder !== null && (
        <KeyFieldRow
          label={WORKSPACE_ID_LABEL} help={WORKSPACE_ID_HELP} placeholder={workspacePlaceholder}
          value={props.workspaceId} onChange={props.onWorkspaceId} lockedReason={lockedReason} testId="key-workspace-field"
        />
      )}
    </>
  )
}
