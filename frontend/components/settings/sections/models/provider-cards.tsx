'use client'

/**
 * PRD-293 US-405, PRD-315 1.2 — the providers on Settings → Models, in the registry's order: first the workspace's
 * own, one folded card each (./use-provider-places.ts says which); then "Add a provider", one folded card holding
 * the rest as folded cards of their own, so only the one a person opens shows its key box. A provider's anchor
 * opens the cards around it. Every provider a workspace may hold a key for is drawn, under a lock too: what the
 * lock stops is a locked row with the server's reason (US-216), never a missing card.
 *
 * A key that passed its check may have moved Auto, or names agents that still cannot run; the follow-up dialog
 * says so (PRD-287 R16).
 *
 * A card is keyed by its provider only and keeps its place while it is open, so a key write that changes the saved
 * keys (a first key stored inactive, a replace or a removal that half worked) re-reads the list without remounting
 * the card: what the write said stays on screen.
 */
import type { ReactNode } from 'react'

import type { ProviderGroupInfo } from '@/components/models/model-types'
import type { ApiKeyOut, PlatformKeyStatus } from '@/components/settings/api-keys-types'
import type { KeyFollowUpFields } from '@/components/settings/models/agents/agent-move-types'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { CardState } from '@/components/settings/parts/use-card-state'
import { useFollowHashOnce } from '@/components/settings/shell/use-scroll-to-hash'
import { KeyFollowUpDialog } from '@/components/settings/models/agents/key-follow-up-dialog'
import { useKeyFollowUp } from '@/components/settings/models/agents/use-key-follow-up'
import { providersForByok, useProviderRegistry } from '@/hooks/use-provider-registry'
import type { ProviderRegistry } from '@/hooks/use-provider-registry'
import type { ModelPolicy } from '@/lib/api/model-policy'
import {
  ADD_A_PROVIDER, ADD_A_PROVIDER_LINE, ADD_ONE_BELOW, NO_PROVIDER_YET, OTHER_PROVIDERS, OTHER_PROVIDERS_LINE,
  YOUR_PROVIDERS, providersLine,
} from './copy'
import { ADD_PROVIDER_CARD } from './models-cards'
import { NestedCards } from './nested-cards'
import { lockOf, lockedProviderOf } from './policy-locks'
import { ProviderCard } from './provider-card'
import type { KeyAccess } from './provider-card'
import { groupFor, keysOf } from './provider-facts'
import type { ProviderView } from './provider-facts'
import { useKeyWrites } from './use-key-writes'
import { useProviderOpening, useProviderPlaces } from './use-provider-places'
import { useUnsavedParts } from './use-unsaved-parts'

export interface ProviderCardsProps {
  readonly keys: readonly ApiKeyOut[]
  readonly policy: ModelPolicy
  readonly ownKeyOn: Readonly<Record<string, boolean>>
  readonly installKeys: PlatformKeyStatus['platform_keys']
  /** The catalogue's providers block; null under the install lock or before it answers. */
  readonly groups: readonly ProviderGroupInfo[] | null
  /** The catalogue has answered, or failed: which providers can be called is as known as it will be. */
  readonly settled: boolean
  readonly readOnly: boolean
  readonly cards: CardState
}

/** One view per provider the registry lets a workspace hold a key for. */
function providerViews(registry: ProviderRegistry, props: Pick<ProviderCardsProps, 'keys' | 'groups' | 'ownKeyOn' | 'installKeys'>): ProviderView[] {
  return providersForByok(registry).map((spec) => ({
    provider: { value: spec.slug, label: spec.label },
    keys: keysOf(props.keys, spec.slug),
    group: groupFor(props.groups, spec.slug),
    ownKeyOn: props.ownKeyOn[spec.slug] === true,
    hasInstallKey: props.installKeys[spec.slug]?.configured === true,
  }))
}

interface AddProviderProps {
  readonly rest: readonly ProviderView[]
  readonly access: KeyAccess
  /** One of its cards holds something typed and not saved. */
  readonly unsaved: boolean
  readonly cards: CardState
  readonly draw: (view: ProviderView) => ReactNode
}

/** This person can add a key to a provider here. */
function canAdd(access: KeyAccess): boolean {
  return !access.readOnly && access.keysLock === null
}

/** The providers this workspace does not use yet, in one folded card; "Other providers" to a person who can add none. */
function AddProviderCard({ rest, access, unsaved, cards, draw }: AddProviderProps) {
  return (
    <SettingsCard
      title={canAdd(access) ? ADD_A_PROVIDER : OTHER_PROVIDERS}
      description={canAdd(access) ? ADD_A_PROVIDER_LINE : access.keysLock ?? OTHER_PROVIDERS_LINE}
      summary={providersLine(rest.map((view) => view.provider.label))} unsaved={unsaved} testId="add-provider"
      {...cards.bind(ADD_PROVIDER_CARD)}
    >
      <NestedCards>{rest.map(draw)}</NestedCards>
    </SettingsCard>
  )
}

export function ProviderCards(props: ProviderCardsProps) {
  const { cards, policy, readOnly } = props
  const registry = useProviderRegistry()
  const followUp = useKeyFollowUp<KeyFollowUpFields>()
  const writes = useKeyWrites(followUp.offer)
  const { unsaved, report } = useUnsavedParts()
  const openingOf = useProviderOpening(cards)
  const access: KeyAccess = { readOnly, keysLock: lockOf(policy, 'workspace_keys'), policy }
  const { yours, rest } = useProviderPlaces({
    views: providerViews(registry, props), lockedProvider: lockedProviderOf(policy), settled: props.settled, cards, unsaved,
  })
  useFollowHashOnce(props.settled)
  const draw = (view: ProviderView) => (
    <ProviderCard key={view.provider.value} view={view} registry={registry} access={access} writes={writes}
      opening={openingOf(view.provider.value)} reportUnsaved={report} />
  )
  return (
    <div className="flex flex-col gap-4" data-testid="provider-cards">
      <h2 className="m-0 pt-1 text-[13px] font-medium leading-normal text-muted-foreground">{YOUR_PROVIDERS}</h2>
      {props.settled && props.groups !== null && yours.length === 0 && (
        <p className="m-0 text-[13px] leading-normal text-foreground" data-testid="no-provider-yet">
          {canAdd(access) ? `${NO_PROVIDER_YET} ${ADD_ONE_BELOW}` : NO_PROVIDER_YET}
        </p>
      )}
      {yours.map(draw)}
      {rest.length > 0 && (
        <AddProviderCard rest={rest} access={access} cards={cards} draw={draw}
          unsaved={rest.some((view) => unsaved.includes(view.provider.value))} />
      )}
      <KeyFollowUpDialog answer={followUp.shown} onClose={followUp.clear} />
    </div>
  )
}
