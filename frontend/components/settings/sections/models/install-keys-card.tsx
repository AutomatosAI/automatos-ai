'use client'

/**
 * PRD-293 US-405, D32 — the install's provider keys, "For the whole install": one secret per provider that may hold
 * an install key in this edition, each Set or Not set, saved and removed on its own, never shown. Cohere's key is
 * drawn under Reranking, where it is used.
 *
 * Every provider is drawn, under the install's lock too: a key the lock stops is a locked row with the server's
 * reason (US-216). When whether the install holds each key could not be read, this card alone says so, with Retry.
 * A key that is set says beside its Remove, and again in the Remove question, which workspaces lose the provider
 * when it goes.
 */
import type { PlatformKeyStatus } from '@/components/settings/api-keys-types'
import { SecretField } from '@/components/settings/parts/secret-field'
import { InstallCard } from '@/components/settings/parts/settings-card'
import { LoadFailed } from '@/components/shared/page/page-parts'
import { providersForPlatformKeys, useProviderRegistry } from '@/hooks/use-provider-registry'
import type { ModelPolicy } from '@/lib/api/model-policy'
import { API_KEY_HELP, INSTALL_KEY_REMOVE_HELP, INSTALL_KEYS_DESCRIPTION, INSTALL_KEYS_FAILED, INSTALL_KEYS_TITLE } from './copy'
import { lockOf } from './policy-locks'
import { COHERE_PROVIDER } from './use-install-key-writes'
import type { InstallKeyWrites } from './use-install-key-writes'

export interface InstallKeysCardProps {
  readonly policy: ModelPolicy
  readonly installKeys: PlatformKeyStatus['platform_keys']
  readonly failed: boolean
  readonly retry: () => void
  readonly keys: InstallKeyWrites
}

function KeyRows({ policy, installKeys, keys }: Omit<InstallKeysCardProps, 'failed' | 'retry'>) {
  const registry = useProviderRegistry()
  const lock = lockOf(policy, 'install_keys') ?? undefined
  const providers = providersForPlatformKeys(registry).filter((spec) => spec.slug !== COHERE_PROVIDER)
  return (
    <>
      {providers.map((spec) => {
        const isSet = installKeys[spec.slug]?.configured === true
        return (
          <SecretField
            key={spec.slug} label={spec.label} help={isSet ? `${API_KEY_HELP} ${INSTALL_KEY_REMOVE_HELP}` : API_KEY_HELP}
            keyName={spec.slug} isSet={isSet} lockedReason={lock}
            onSave={(value) => keys.save(spec.slug, value)} onRemove={() => keys.remove(spec.slug)}
            removeWarning={INSTALL_KEY_REMOVE_HELP}
            testId={`install-key-${spec.slug}`}
          />
        )
      })}
    </>
  )
}

export function InstallKeysCard({ failed, retry, ...rows }: InstallKeysCardProps) {
  return (
    <InstallCard alwaysOpen title={INSTALL_KEYS_TITLE} description={INSTALL_KEYS_DESCRIPTION} testId="install-keys-card">
      {failed ? (
        <div className="py-4">
          <LoadFailed message={INSTALL_KEYS_FAILED} onRetry={retry} testId="install-keys-failed" />
        </div>
      ) : <KeyRows {...rows} />}
    </InstallCard>
  )
}
