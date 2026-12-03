'use client'

/**
 * Settings → Models, section 4: **Providers** (PRD-287 §4.5; the Model keys tab of PRD-54 before it).
 *
 * One block for each provider a workspace may hold a key for (`models/provider-block.tsx`): its key state,
 * who pays and how many models from the catalogue's providers block, then the key row it always had (the
 * saved key masked, "use my key", Test, Delete) with Add key and Replace. Where the install keeps keys to
 * itself (D14) no key is added or replaced and the card says so; under an install lock only the locked
 * provider is listed and no key is saved. "Where model calls go" follows (PRD-285 US-203).
 *
 * The Models tab passes what it read once for the page; rendered alone the card still lists the keys.
 * A Test that passed and has something to say (Auto moved, agents that still cannot run, PRD-287 R16) shows
 * it in a dialog (`models/agents/key-follow-up-dialog.tsx`).
 */
import { useState } from 'react'
import { Key, Loader2, XCircle } from 'lucide-react'

import type { ProviderGroupInfo } from '@/components/models/model-types'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { canonicalProvider } from '@/lib/api/model-policy'
import type { ApiKeyOut, ApiKeyTestResult } from './api-keys-types'
import { DeleteApiKeyDialog } from './DeleteApiKeyDialog'
import { ModelPolicyNotice } from './ModelPolicyNotice'
import { KeyFollowUpDialog } from './models/agents/key-follow-up-dialog'
import { useKeyFollowUp } from './models/agents/use-key-follow-up'
import { KEYS_KEPT_BY_INSTALL, PROVIDERS_DESCRIPTION, PROVIDERS_TITLE } from './models/models-copy'
import { ProviderBlock } from './models/provider-block'
import { ReplaceKeyDialog } from './models/replace-key-dialog'
import type { ReplaceTarget } from './models/replace-key-dialog'
import { useApiKeysMutations } from './use-api-keys-mutations'
import { keysOf, useProviderKeys } from './use-provider-keys'
import { WhereCallsGoCard } from './WhereCallsGoCard'

export interface ApiKeysSettingsTabProps {
  /** The catalogue's providers block (null under the install lock, or not read). */
  groups?: readonly ProviderGroupInfo[] | null
  /** Providers whose list a system admin can refresh. */
  syncable?: readonly string[]
  /** Provider slugs whose list is being refreshed now. */
  syncing?: readonly string[]
  onSync?: (provider: string, label: string) => void
  /** An owner or admin of the workspace: Add key and Replace. */
  canManage?: boolean
  /** The workspace's role is known (false while it loads). */
  roleKnown?: boolean
  isSystemAdmin?: boolean
}

const NONE: readonly string[] = []

function groupFor(groups: readonly ProviderGroupInfo[] | null, slug: string): ProviderGroupInfo | null {
  return groups?.find((group) => canonicalProvider(group.provider) === canonicalProvider(slug)) ?? null
}

function KeysLoadState({ isError, onRetry }: { isError: boolean; onRetry: () => void }) {
  if (!isError) {
    return (
      <div className="flex items-center justify-center py-10">
        <Loader2 className="h-5 w-5 animate-spin text-muted-foreground" />
        <span className="ml-2 text-sm text-muted-foreground">Loading keys...</span>
      </div>
    )
  }
  return (
    <div className="flex flex-col items-center justify-center py-10 text-muted-foreground">
      <XCircle className="h-6 w-6 mb-2 text-destructive" />
      <p className="text-sm">Failed to load model keys.</p>
      <Button variant="outline" size="sm" className="mt-2" onClick={onRetry}>
        Retry
      </Button>
    </div>
  )
}

export function ApiKeysSettingsTab(props: ApiKeysSettingsTabProps) {
  const { groups = null, syncable = NONE, syncing = NONE, onSync, canManage = true, roleKnown = true } = props
  const { isSystemAdmin = false } = props
  const data = useProviderKeys()
  const [deleteTarget, setDeleteTarget] = useState<ApiKeyOut | null>(null)
  const [replaceTarget, setReplaceTarget] = useState<ReplaceTarget | null>(null)
  const { deleteKeyMutation, testKeyMutation, saveByokMutation, testingKeyId } = useApiKeysMutations()
  const tested = useKeyFollowUp<ApiKeyTestResult>()
  const { policy } = data
  const access = { canManage, roleKnown, keysKept: data.keysKept, locked: policy.locked, isSystemAdmin }

  return (
    <div className="space-y-6">
      <Card className="glass-card border-border/40" data-testid="providers-card">
        <CardHeader className="pb-3">
          <div className="flex items-center gap-2">
            <Key className="h-4 w-4 text-muted-foreground" />
            <CardTitle className="text-base">{PROVIDERS_TITLE}</CardTitle>
          </div>
          <CardDescription className="text-xs">{PROVIDERS_DESCRIPTION}</CardDescription>
          <ModelPolicyNotice locked={policy.locked} policy={policy} className="mt-4" />
          {data.keysKept && <p className="text-sm text-muted-foreground" data-testid="keys-kept-by-install">{KEYS_KEPT_BY_INSTALL}</p>}
        </CardHeader>
        <CardContent className="pt-0">
          {data.isLoading || data.isError ? (
            <KeysLoadState isError={data.isError} onRetry={data.retry} />
          ) : (
            <div className="space-y-3">
              {data.providers.map((p) => {
                const keys = keysOf(data.keys, p.value)
                return (
                  <ProviderBlock
                    key={p.value}
                    row={{
                      provider: p,
                      keys,
                      byokOn: data.byokOverrides[p.value] ?? false,
                      hasPlatformKey: data.platformKeys[p.value]?.configured ?? false,
                      testingKeyId,
                      // Keys kept to the install: Test and switching on are refused there too (D14).
                      locked: policy.locked || data.keysKept,
                      lockedProvider: policy.provider,
                      // Only the switched override: the backend merges it, and under a lock a stale
                      // override still on for another provider must not get this one refused (422).
                      onToggleByok: (enabled) => saveByokMutation.mutate({ [p.value]: enabled }),
                      onTest: (id) => testKeyMutation.mutate(id, { onSuccess: (result) => void tested.offer(result) }),
                      onDelete: setDeleteTarget,
                    }}
                    group={groupFor(groups, p.value)}
                    access={access}
                    addressLabel={data.addressLabel(p.value)}
                    syncable={syncable.includes(p.value)}
                    syncing={syncing.includes(p.value)}
                    onSync={() => onSync?.(p.value, p.label)}
                    onReplace={() => setReplaceTarget({ provider: p, keys })}
                  />
                )
              })}
            </div>
          )}
        </CardContent>
      </Card>

      <WhereCallsGoCard />

      <DeleteApiKeyDialog
        target={deleteTarget}
        isPending={deleteKeyMutation.isLoading}
        onClose={() => setDeleteTarget(null)}
        onConfirm={(id) => deleteKeyMutation.mutate(id, { onSuccess: () => setDeleteTarget(null) })}
      />
      <ReplaceKeyDialog target={replaceTarget} onClose={() => setReplaceTarget(null)} />
      <KeyFollowUpDialog answer={tested.shown} onClose={tested.clear} />
    </div>
  )
}
