'use client'

/**
 * PRD-293 US-405 — the providers on Settings → Models: one card per provider a workspace may hold a key for,
 * in the registry's order. Every provider is drawn, under a lock too: what the lock stops is a locked row with
 * the server's reason (US-216), never a missing card.
 *
 * A key that passed its check may have moved Auto, or names agents that still cannot run; the follow-up dialog
 * says so (PRD-287 R16).
 *
 * A card is keyed by its provider only, so a key write that changes the saved keys (a first key stored inactive,
 * a replace or a removal that half worked) re-reads the list without remounting the card: what the write said
 * stays on screen.
 */
import type { ProviderGroupInfo } from '@/components/models/model-types'
import type { ApiKeyOut, PlatformKeyStatus } from '@/components/settings/api-keys-types'
import type { KeyFollowUpFields } from '@/components/settings/models/agents/agent-move-types'
import { KeyFollowUpDialog } from '@/components/settings/models/agents/key-follow-up-dialog'
import { useKeyFollowUp } from '@/components/settings/models/agents/use-key-follow-up'
import { providersForByok, useProviderRegistry } from '@/hooks/use-provider-registry'
import type { ProviderRegistry } from '@/hooks/use-provider-registry'
import type { ModelPolicy } from '@/lib/api/model-policy'
import { lockOf } from './policy-locks'
import { ProviderCard } from './provider-card'
import type { KeyAccess } from './provider-card'
import { groupFor, keysOf } from './provider-facts'
import type { ProviderView } from './provider-facts'
import { useKeyWrites } from './use-key-writes'

export interface ProviderCardsProps {
  readonly keys: readonly ApiKeyOut[]
  readonly policy: ModelPolicy
  readonly ownKeyOn: Readonly<Record<string, boolean>>
  readonly installKeys: PlatformKeyStatus['platform_keys']
  /** The catalogue's providers block; null under the install lock or before it answers. */
  readonly groups: readonly ProviderGroupInfo[] | null
  readonly readOnly: boolean
}

/** One view per provider the registry lets a workspace hold a key for. */
function providerViews(registry: ProviderRegistry, props: Omit<ProviderCardsProps, 'policy' | 'readOnly'>): ProviderView[] {
  return providersForByok(registry).map((spec) => ({
    provider: { value: spec.slug, label: spec.label },
    keys: keysOf(props.keys, spec.slug),
    group: groupFor(props.groups, spec.slug),
    ownKeyOn: props.ownKeyOn[spec.slug] === true,
    hasInstallKey: props.installKeys[spec.slug]?.configured === true,
  }))
}

export function ProviderCards(props: ProviderCardsProps) {
  const registry = useProviderRegistry()
  const followUp = useKeyFollowUp<KeyFollowUpFields>()
  const writes = useKeyWrites(followUp.offer)
  const access: KeyAccess = { readOnly: props.readOnly, keysLock: lockOf(props.policy, 'workspace_keys'), policy: props.policy }
  return (
    <div className="flex flex-col gap-4" data-testid="provider-cards">
      {providerViews(registry, props).map((view) => (
        <ProviderCard key={view.provider.value} view={view} registry={registry} access={access} writes={writes} />
      ))}
      <KeyFollowUpDialog answer={followUp.shown} onClose={followUp.clear} />
    </div>
  )
}
