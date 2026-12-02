'use client'

import { useMemo, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Key, Loader2, XCircle, Shield } from 'lucide-react'
import { apiClient } from '@/lib/api-client'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { providersForByok, useProviderRegistry } from '@/hooks/use-provider-registry'
import { useModelPolicy } from '@/hooks/use-model-policy'
import { canonicalProvider } from '@/lib/api/model-policy'
import { AddApiKeyDialog } from './AddApiKeyDialog'
import { ApiKeyProviderRow } from './ApiKeyProviderRow'
import { DeleteApiKeyDialog } from './DeleteApiKeyDialog'
import { ModelPolicyNotice } from './ModelPolicyNotice'
import { WhereCallsGoCard } from './WhereCallsGoCard'
import { useApiKeysMutations } from './use-api-keys-mutations'
import type { ApiKeyOut, ByokPreferences, PlatformKeyStatus } from './api-keys-types'

export function ApiKeysSettingsTab() {
  const queryClient = useQueryClient()
  const [deleteTarget, setDeleteTarget] = useState<ApiKeyOut | null>(null)
  const { deleteKeyMutation, testKeyMutation, saveByokMutation, testingKeyId } = useApiKeysMutations()
  const policy = useModelPolicy()

  // PRD-236 / PRD-284 US-302: the provider list is the backend registry, filtered
  // to the locked provider when an install-wide model lock is active.
  const registry = useProviderRegistry()
  const PROVIDERS = useMemo(() => {
    const all = providersForByok(registry).map((p) => ({ value: p.slug, label: p.label }))
    if (policy.locked && policy.provider) {
      return all.filter((p) => canonicalProvider(p.value) === policy.provider)
    }
    return all
  }, [registry, policy.locked, policy.provider])

  const {
    data: keys = [],
    isLoading,
    isError,
  } = useQuery<ApiKeyOut[]>({
    queryKey: ['api-keys'],
    queryFn: () => apiClient.get<ApiKeyOut[]>('/api/keys'),
  })

  const { data: platformStatus } = useQuery<PlatformKeyStatus>({
    queryKey: ['platform-key-status'],
    queryFn: () => apiClient.get<PlatformKeyStatus>('/api/keys/platform-status'),
  })

  const { data: byokPrefs } = useQuery<ByokPreferences>({
    queryKey: ['byok-preferences'],
    queryFn: () => apiClient.get<ByokPreferences>('/api/workspaces/current/byok-preferences'),
  })

  const byokOverrides = byokPrefs?.byok_overrides ?? {}
  const platformKeys = platformStatus?.platform_keys ?? {}

  function handleDelete(id: number) {
    deleteKeyMutation.mutate(id, { onSuccess: () => setDeleteTarget(null) })
  }

  return (
    <div className="space-y-6">
      <Card className="glass-card border-border/40">
        <CardHeader>
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="rounded-lg bg-primary/10 p-2">
                <Shield className="h-5 w-5 text-primary" />
              </div>
              <div>
                <CardTitle className="text-xl">Model keys</CardTitle>
                <CardDescription className="mt-1">
                  Manage your personal (BYOK) model-provider keys. Toggle per-provider
                  to control which key is used for chat and agent execution.
                </CardDescription>
              </div>
            </div>
            <AddApiKeyDialog providers={PROVIDERS} disabled={policy.locked} />
          </div>
          <ModelPolicyNotice locked={policy.locked} policy={policy} className="mt-4" />
        </CardHeader>
      </Card>

      <Card className="glass-card border-border/40">
        <CardHeader className="pb-3">
          <div className="flex items-center gap-2">
            <Key className="h-4 w-4 text-muted-foreground" />
            <CardTitle className="text-base">Your model keys</CardTitle>
          </div>
          <CardDescription className="text-xs">
            Add your own keys per provider. Toggle to override platform keys.
          </CardDescription>
        </CardHeader>
        <CardContent className="pt-0">
          {isLoading ? (
            <div className="flex items-center justify-center py-10">
              <Loader2 className="h-5 w-5 animate-spin text-muted-foreground" />
              <span className="ml-2 text-sm text-muted-foreground">Loading keys...</span>
            </div>
          ) : isError ? (
            <div className="flex flex-col items-center justify-center py-10 text-muted-foreground">
              <XCircle className="h-6 w-6 mb-2 text-destructive" />
              <p className="text-sm">Failed to load model keys.</p>
              <Button
                variant="outline"
                size="sm"
                className="mt-2"
                onClick={() => queryClient.invalidateQueries({ queryKey: ['api-keys'] })}
              >
                Retry
              </Button>
            </div>
          ) : (
            <div className="space-y-2">
              {PROVIDERS.map((p) => (
                <ApiKeyProviderRow
                  key={p.value}
                  provider={p}
                  keys={keys.filter((k) => canonicalProvider(k.provider) === canonicalProvider(p.value))}
                  byokOn={byokOverrides[p.value] ?? false}
                  hasPlatformKey={platformKeys[p.value]?.configured ?? false}
                  testingKeyId={testingKeyId}
                  locked={policy.locked}
                  lockedProvider={policy.provider}
                  // Only the switched override: the backend merges it, and under a lock a stale
                  // override still on for another provider must not get this one refused (422).
                  onToggleByok={(enabled) => saveByokMutation.mutate({ [p.value]: enabled })}
                  onTest={(id) => testKeyMutation.mutate(id)}
                  onDelete={setDeleteTarget}
                />
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      <WhereCallsGoCard />

      <DeleteApiKeyDialog
        target={deleteTarget}
        isPending={deleteKeyMutation.isPending}
        onClose={() => setDeleteTarget(null)}
        onConfirm={handleDelete}
      />
    </div>
  )
}
