'use client'

/**
 * PRD-293 US-405 (PRD-287 §4.5) — the parts of a provider's card beside its rows: the line under its title
 * (how many models, who pays, the key's state; why it cannot be called; the saved address; Bedrock's region), the
 * one line of the closed card (PRD-315 1.1) and Azure's deployments for this workspace.
 *
 * Azure's deployments are read and written through routes that need an owner or admin, so a reader's card has
 * none. They are named, changed and removed only while the workspace calls Azure on its own key; otherwise the
 * ones already named are listed without actions, with why.
 */
import { endpointLabel } from '@/hooks/use-provider-registry'
import type { ProviderRegistry } from '@/hooks/use-provider-registry'
import { AzureDeployments } from '@/components/settings/models/azure/azure-deployments'
import {
  NOT_ON_OWN_KEY, YOUR_DEPLOYMENTS, YOUR_DEPLOYMENTS_DESCRIPTION,
} from '@/components/settings/models/azure/deployment-copy'
import { addressLine, regionLine } from './copy'
import { AZURE_PROVIDER, closedLine, factsLine, notCallableReason, onOwnAzureKey } from './provider-facts'
import type { ProviderView } from './provider-facts'
import type { KeyAccess } from './provider-card'

export interface ProviderLineProps {
  readonly view: ProviderView
  readonly registry: ProviderRegistry
  /** A workspace cannot save a key here: the server's sentence says who sets them. */
  readonly keysKept: boolean
}

export function ProviderLine({ view, registry, keysKept }: ProviderLineProps) {
  const facts = factsLine(view.group)
  const why = notCallableReason(view, keysKept)
  const address = view.keys[0]?.base_url
  const region = view.group?.region
  return (
    <span className="flex flex-col gap-0.5" data-testid="provider-facts">
      {facts && <span>{facts}</span>}
      {why && <span className="text-warning" data-testid="provider-not-callable">{why}</span>}
      {address && <span data-testid="key-address">{addressLine(endpointLabel(registry, view.provider.value), address)}</span>}
      {!address && region && <span data-testid="bedrock-region">{regionLine(region)}</span>}
    </span>
  )
}

/** The closed card's line; a fault is said in words and in the warning colour. */
export function ProviderSummary({ view, lockedProvider }: { readonly view: ProviderView; readonly lockedProvider: string | null }) {
  const line = closedLine(view, lockedProvider)
  return <span className={line.problem ? 'text-warning' : undefined}>{line.text}</span>
}

export interface ProviderAzureProps {
  readonly view: ProviderView
  readonly access: KeyAccess
  readonly onTyped: (typed: boolean) => void
}

/** Azure's deployments for this workspace, for an owner or admin; nothing for another provider. */
export function ProviderAzure({ view, access, onTyped }: ProviderAzureProps) {
  if (view.provider.value !== AZURE_PROVIDER || access.readOnly) return null
  const writable = access.keysLock === null && onOwnAzureKey(view.group)
  const notice = writable ? null : access.keysLock ?? NOT_ON_OWN_KEY
  return (
    <div className="border-t border-border/30 pt-3">
      <AzureDeployments scope="workspace" title={YOUR_DEPLOYMENTS} description={YOUR_DEPLOYMENTS_DESCRIPTION}
        writable={writable} notice={notice} onTyped={onTyped} />
    </div>
  )
}
