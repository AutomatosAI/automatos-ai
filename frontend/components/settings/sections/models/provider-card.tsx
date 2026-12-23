'use client'

/**
 * PRD-293 US-405, §4.7, US-210, US-216 — one provider's card on Settings → Models, as the frame draws it: under
 * its name how many models, who pays, the key's state and, when it cannot be called, why; then its rows.
 *
 * - **API key**, a secret (D32): Set or Not set, when and by whom; Replace and Remove for an owner or admin,
 *   saved on its own with its own Save key; never shown. A reader sees the state and who can change it.
 * - The fields the provider's key carries (Azure's endpoint, your own server's address, an organization key's
 *   workspace), sent with the key. Your own server's Save address sends the key typed above it too, if any.
 * - **Use my key**, a switch saved at once.
 * - **Key check**: the key's state and Test.
 * - Your own server's models; Azure's deployments for this workspace.
 *
 * A control the model policy locks (keys kept to the install, the install's lock) is a locked row with the
 * server's reason. The card carries the anchor `#model-provider-<provider>` that other screens link to.
 *
 * The card opens and closes (PRD-315 1.1). Closed, it says how many models, who pays and the key's state, or what is
 * wrong, and "Unsaved" while a key, an address or a workspace typed in it is not saved; what was typed is kept.
 */
import { useState } from 'react'

import { StateChip } from '@/components/settings/parts/chips'
import { SecretField } from '@/components/settings/parts/secret-field'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { SwitchRow } from '@/components/settings/parts/switch-row'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { OWN_SERVER_PROVIDER } from '@/components/settings/own-server/own-server-types'
import type { ApiKeyOut } from '@/components/settings/api-keys-types'
import { keyIsOptional, providerNotes } from '@/hooks/use-provider-registry'
import type { ProviderRegistry } from '@/hooks/use-provider-registry'
import { canonicalProvider } from '@/lib/api/model-policy'
import type { ModelPolicy } from '@/lib/api/model-policy'
import { providerBlockAnchor } from '@/lib/settings/models-links'
import { CarriedFields, carriedExtras } from './carried-fields'
import {
  API_KEY_HELP, API_KEY_LABEL, KEY_OPTIONAL_HELP, MANAGERS_ONLY, OWN_KEY_HELP, OWN_KEY_LABEL, SAVE_A_KEY_FIRST,
} from './copy'
import { KeyCheckRow, LockedKeyRemoveRow, ServerModelsRow } from './key-rows'
import { lockedProviderOf, ownKeyLockOf } from './policy-locks'
import { ProviderAzure, ProviderLine, ProviderSummary } from './provider-parts'
import { keyStateWords, usingWords } from './provider-facts'
import type { ProviderView } from './provider-facts'
import type { KeyWrites } from './use-key-writes'
import { useReportUnsaved } from './use-unsaved-parts'
import type { UnsavedParts } from './use-unsaved-parts'

/** Who may do what with the workspace's keys, as the section worked it out. */
export interface KeyAccess {
  readonly readOnly: boolean
  /** Why a workspace key cannot be added, replaced or tested now (US-216); null when it can. */
  readonly keysLock: string | null
  readonly policy: ModelPolicy
}

export interface ProviderCardProps {
  readonly view: ProviderView
  readonly registry: ProviderRegistry
  readonly access: KeyAccess
  readonly writes: KeyWrites
  readonly opening: CardOpening
  /** Told, by provider, whether the card holds something typed and not saved. */
  readonly reportUnsaved: UnsavedParts['report']
}

/** Why the switch cannot be moved now, or undefined. */
function ownKeyReason({ view, access }: Pick<ProviderCardProps, 'view' | 'access'>): string | undefined {
  if (access.readOnly) return MANAGERS_ONLY
  const locked = ownKeyLockOf(access.policy, view.ownKeyOn)
  if (locked) return locked
  return view.keys.length === 0 && !view.ownKeyOn ? SAVE_A_KEY_FIRST : undefined
}

function OwnKeyRow({ view, access, writes }: Pick<ProviderCardProps, 'view' | 'access' | 'writes'>) {
  return (
    <SwitchRow
      label={OWN_KEY_LABEL} help={OWN_KEY_HELP} checked={view.ownKeyOn} readOnly={access.readOnly}
      lockedReason={ownKeyReason({ view, access })} testId="own-key-switch"
      marks={<StateChip tone="resting" testId="key-in-use">{usingWords(view, lockedProviderOf(access.policy))}</StateChip>}
      onSave={(next) => writes.switchOwnKey(view.provider.value, next)}
    />
  )
}

interface CarriedInputs {
  /** The saved key these inputs were started from; null when none was saved. */
  readonly keyId: number | null
  readonly address: string
  readonly workspaceId: string
}

function startedFrom(saved: ApiKeyOut | undefined): CarriedInputs {
  return { keyId: saved?.id ?? null, address: saved?.base_url ?? '', workspaceId: '' }
}

/**
 * The fields a key carries, as typed. When the saved key changes (a new key saved, a key removed), they start again
 * from it, as they did when the card was drawn; nothing else in the card is drawn again.
 */
function useCarriedInputs(saved: ApiKeyOut | undefined) {
  const [inputs, setInputs] = useState<CarriedInputs>(() => startedFrom(saved))
  const current = inputs.keyId === (saved?.id ?? null) ? inputs : startedFrom(saved)
  if (current !== inputs) setInputs(current)
  return {
    address: current.address,
    workspaceId: current.workspaceId,
    /** Something typed since they started: another address, or a workspace. */
    typed: current.address.trim() !== (saved?.base_url ?? '').trim() || current.workspaceId.trim() !== '',
    setAddress: (address: string) => setInputs((prev) => ({ ...prev, address })),
    setWorkspaceId: (workspaceId: string) => setInputs((prev) => ({ ...prev, workspaceId })),
  }
}

export function ProviderCard({ view, registry, access, writes, opening, reportUnsaved }: ProviderCardProps) {
  const slug = view.provider.value
  const { address, setAddress, workspaceId, setWorkspaceId, typed } = useCarriedInputs(view.keys[0])
  const [typedKey, setTypedKey] = useState('')
  const [deploymentTyped, setDeploymentTyped] = useState(false)
  const unsaved = typed || deploymentTyped || typedKey.trim() !== ''
  useReportUnsaved(reportUnsaved, slug, unsaved)
  const [addressSaves, setAddressSaves] = useState(0)
  const optional = keyIsOptional(registry, slug)
  const saved = view.keys[0]
  const editable = !access.readOnly && access.keysLock === null
  const keyReason = access.readOnly ? MANAGERS_ONLY : access.keysLock ?? undefined
  const save = (value: string, keyOptional = false) => writes.saveKey({
    provider: slug, value, saved: view.keys, keyOptional,
    extras: carriedExtras(registry, slug, { address, workspaceId }),
  })
  const saveAddress = async () => {
    await save(typedKey, true)
    setAddressSaves((count) => count + 1) // draws the key's row again, so its field closes with the key saved
  }
  const help = [API_KEY_HELP, optional ? KEY_OPTIONAL_HELP : null, ...providerNotes(registry, slug)].filter(Boolean).join(' ')
  return (
    <div data-testid="provider-block" data-provider={slug}>
      <SettingsCard
        id={providerBlockAnchor(canonicalProvider(slug))} title={view.provider.label} {...opening} unsaved={unsaved}
        summary={<ProviderSummary view={view} lockedProvider={lockedProviderOf(access.policy)} />}
        description={<ProviderLine view={view} registry={registry} keysKept={access.keysLock !== null} />}
      >
        <SecretField
          key={addressSaves} onTyped={setTypedKey}
          label={API_KEY_LABEL} help={help} isSet={view.keys.length > 0} setAt={saved?.set_at} setBy={saved?.set_by_name}
          readOnly={access.readOnly} lockedReason={keyReason} testId="workspace-key"
          onSave={(value) => save(value)} onRemove={view.keys.length > 0 ? () => writes.removeKeys(view.keys) : undefined}
        />
        {!access.readOnly && access.keysLock !== null && view.keys.length > 0 && (
          <LockedKeyRemoveRow label={API_KEY_LABEL} onRemove={() => writes.removeKeys(view.keys)} />
        )}
        <CarriedFields
          registry={registry} provider={slug} lockedReason={editable ? null : keyReason ?? MANAGERS_ONLY}
          address={address} onAddress={setAddress} workspaceId={workspaceId} onWorkspaceId={setWorkspaceId}
          onSaveAddress={optional ? saveAddress : undefined}
        />
        <OwnKeyRow view={view} access={access} writes={writes} />
        {saved && (
          <KeyCheckRow
            key={saved.id}
            state={keyStateWords(view.group, view.keys)} inactive={!view.keys.some((key) => key.is_active)}
            readOnly={access.readOnly} lockedReason={access.readOnly ? MANAGERS_ONLY : access.keysLock}
            onTest={() => writes.testKey(saved.id)}
          />
        )}
        {slug === OWN_SERVER_PROVIDER && saved && !access.policy.locked && <ServerModelsRow readOnly={access.readOnly} />}
        <ProviderAzure view={view} access={access} onTyped={setDeploymentTyped} />
      </SettingsCard>
    </div>
  )
}
