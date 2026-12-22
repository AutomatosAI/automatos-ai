'use client'

/**
 * PRD-293 US-405, D32 — the install's provider keys, "For the whole install": one secret per provider that may hold
 * an install key in this edition, each Set or Not set, saved and removed on its own, never shown. Cohere's key is
 * drawn under Reranking, where it is used.
 *
 * Every provider is drawn, under the install's lock too: a key the lock stops is a locked row with the server's
 * reason (US-216). When whether the install holds each key could not be read, this card alone says so, with Retry.
 * A key that is set says beside its Remove, and again in the Remove question, which workspaces lose the provider
 * when it goes. Closed, the card says how many are set, and "Unsaved" while a key is typed and not saved.
 */
import type { PlatformKeyStatus } from '@/components/settings/api-keys-types'
import { SecretField } from '@/components/settings/parts/secret-field'
import { InstallCard } from '@/components/settings/parts/settings-card'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { LoadFailed } from '@/components/shared/page/page-parts'
import type { ProviderRegistry, ProviderSpec } from '@/hooks/use-provider-registry'
import type { ModelPolicy } from '@/lib/api/model-policy'
import { API_KEY_HELP, INSTALL_KEY_REMOVE_HELP, INSTALL_KEYS_DESCRIPTION, INSTALL_KEYS_FAILED, INSTALL_KEYS_TITLE } from './copy'
import { installKeyProviders, installKeysSummary } from './install-summaries'
import { lockOf } from './policy-locks'
import type { InstallKeyWrites } from './use-install-key-writes'
import { useTypedReport } from './use-unsaved-parts'
import type { UnsavedParts } from './use-unsaved-parts'

export interface InstallKeysCardProps {
  readonly policy: ModelPolicy
  readonly registry: ProviderRegistry
  readonly installKeys: PlatformKeyStatus['platform_keys']
  readonly failed: boolean
  readonly retry: () => void
  readonly keys: InstallKeyWrites
  readonly typed: UnsavedParts
  readonly opening: CardOpening
}

interface KeyRowProps extends Pick<InstallKeysCardProps, 'keys' | 'typed'> {
  readonly spec: ProviderSpec
  readonly isSet: boolean
  readonly lock: string | undefined
}

function KeyRow({ spec, isSet, lock, keys, typed }: KeyRowProps) {
  const onTyped = useTypedReport(typed.report, spec.slug)
  return (
    <SecretField
      label={spec.label} help={isSet ? `${API_KEY_HELP} ${INSTALL_KEY_REMOVE_HELP}` : API_KEY_HELP}
      keyName={spec.slug} isSet={isSet} lockedReason={lock} onTyped={onTyped}
      onSave={(value) => keys.save(spec.slug, value)} onRemove={() => keys.remove(spec.slug)}
      removeWarning={INSTALL_KEY_REMOVE_HELP}
      testId={`install-key-${spec.slug}`}
    />
  )
}

export function InstallKeysCard({ policy, registry, installKeys, failed, retry, keys, typed, opening }: InstallKeysCardProps) {
  const lock = lockOf(policy, 'install_keys') ?? undefined
  const providers = installKeyProviders(registry)
  return (
    <InstallCard
      title={INSTALL_KEYS_TITLE} description={INSTALL_KEYS_DESCRIPTION} testId="install-keys-card"
      summary={installKeysSummary(registry, installKeys, failed)} {...opening}
      unsaved={providers.some((spec) => typed.unsaved.includes(spec.slug))}
    >
      {failed ? (
        <div className="py-4">
          <LoadFailed message={INSTALL_KEYS_FAILED} onRetry={retry} testId="install-keys-failed" />
        </div>
      ) : providers.map((spec) => (
        <KeyRow key={spec.slug} spec={spec} isSet={installKeys[spec.slug]?.configured === true} lock={lock} keys={keys} typed={typed} />
      ))}
    </InstallCard>
  )
}
