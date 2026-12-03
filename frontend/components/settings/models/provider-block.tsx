'use client'

/**
 * PRD-287 §4.5, section 4 — one provider's block: how many of its models this workspace can use, who pays,
 * the state of the workspace's own key, then the key row as it was on the Model keys tab (the saved key
 * masked, and for an owner or admin the "use my key" switch, Test and Delete; `ApiKeyProviderRow`), with
 * **Add key** and **Replace** for an owner or admin; everyone else reads the key's state only. Azure OpenAI carries its endpoint and its deployments; your own model server its
 * address and "Models on your server" (the row's Models button). A system admin can update the provider's
 * list here when it has one.
 * Bedrock's block also says which region the install's Bedrock calls go to.
 */
import { Loader2, RefreshCw } from 'lucide-react'

import { groupModelCount, whoPaysLabel } from '@/components/models/model-copy'
import type { ProviderGroupInfo } from '@/components/models/model-types'
import { Button } from '@/components/ui/button'
import { canonicalProvider } from '@/lib/api/model-policy'
import { providerBlockAnchor } from '@/lib/settings/models-links'
import { AddApiKeyDialog } from '../AddApiKeyDialog'
import { ApiKeyProviderRow } from '../ApiKeyProviderRow'
import type { ApiKeyProviderRowProps } from '../ApiKeyProviderRow'
import { AZURE_PROVIDER, AzureSections } from './azure/azure-sections'
import { ADD_KEY, ASK_FOR_A_KEY, KEY_STATE_WORDS, UPDATE_LIST, bedrockRegion, keyAddress, updateListFor } from './models-copy'

/** Who may do what with this provider's key, as the tab worked it out. */
export interface KeyAccess {
  /** An owner or admin: may add, replace and see the deployments. */
  canManage: boolean
  /** The workspace's role is known: until then neither Add key nor the ask line is drawn. */
  roleKnown: boolean
  /** The install keeps keys to itself (D14): no key is added or replaced. */
  keysKept: boolean
  /** Under the install lock no key is saved. */
  locked: boolean
  isSystemAdmin: boolean
}

export interface ProviderBlockProps {
  row: ApiKeyProviderRowProps
  group: ProviderGroupInfo | null
  access: KeyAccess
  /** The address field's word for this provider ("Endpoint", "Address"). */
  addressLabel: string
  /** This provider's list can be refreshed (a system admin's Update list). */
  syncable: boolean
  syncing: boolean
  onSync: () => void
  onReplace: () => void
}

function BlockFacts({ group }: { group: ProviderGroupInfo | null }) {
  if (!group) return null
  const pays = group.callable ? whoPaysLabel(group.who_pays) : null
  const keyState = group.key_state ? KEY_STATE_WORDS[group.key_state] ?? null : null
  const facts = [groupModelCount(group.model_count), pays, keyState].filter(Boolean).join(' · ')
  return (
    <div className="space-y-1 px-1 text-xs text-muted-foreground" data-testid="provider-facts">
      <p>{facts}</p>
      {!group.callable && group.reason && <p className="text-warning">{group.reason.message}</p>}
    </div>
  )
}

function KeyActions({ row, access, syncable, syncing, onSync }: Omit<ProviderBlockProps, 'group' | 'addressLabel' | 'onReplace'>) {
  const noKey = row.keys.length === 0
  const mayAdd = noKey && access.canManage && !access.keysKept && !access.locked
  const asks = noKey && access.roleKnown && !access.canManage && !access.keysKept && !access.locked
  const updates = access.isSystemAdmin && syncable
  if (!mayAdd && !asks && !updates) return null
  return (
    <div className="flex flex-wrap items-center gap-2 px-1">
      {mayAdd && <AddApiKeyDialog providers={[row.provider]} forProvider={row.provider} triggerLabel={ADD_KEY} />}
      {asks && <span className="text-xs text-muted-foreground" data-testid="ask-for-a-key">{ASK_FOR_A_KEY}</span>}
      {updates && (
        <Button type="button" variant="ghost" size="sm" className="rounded-full text-xs" disabled={syncing} onClick={onSync}
          aria-label={updateListFor(row.provider.label)}>
          {syncing ? <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden="true" /> : <RefreshCw className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />}
          {UPDATE_LIST}
        </Button>
      )}
    </div>
  )
}

export function ProviderBlock(props: ProviderBlockProps) {
  const { row, group, access, addressLabel, onReplace } = props
  const mayReplace = access.canManage && !access.keysKept && !access.locked
  const address = row.keys[0]?.base_url ?? null
  return (
    <div id={providerBlockAnchor(canonicalProvider(row.provider.value))} className="space-y-2 rounded-2xl border border-border/30 bg-secondary/10 p-2"
      data-testid="provider-block" data-provider={row.provider.value}>
      <ApiKeyProviderRow {...row} canManage={access.canManage} onReplace={mayReplace ? onReplace : undefined} />
      <BlockFacts group={group} />
      {address && <p className="px-1 text-xs text-muted-foreground" data-testid="key-address">{keyAddress(addressLabel, address)}</p>}
      {group?.region && <p className="px-1 text-xs text-muted-foreground" data-testid="bedrock-region">{bedrockRegion(group.region)}</p>}
      <KeyActions row={row} access={access} syncable={props.syncable} syncing={props.syncing} onSync={props.onSync} />
      {row.provider.value === AZURE_PROVIDER && (
        <AzureSections group={group} canManage={access.canManage} keysKept={access.keysKept} isSystemAdmin={access.isSystemAdmin} />
      )}
    </div>
  )
}
