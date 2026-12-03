'use client'

/**
 * One provider's row in the "Your API Keys" list (PRD-54, issue #830).
 *
 * A key that failed save-time validation is stored `is_active=false` and
 * never resolves, but it still appears here — marked Inactive, with Test
 * still reachable — instead of looking like no key was ever saved.
 */
import { Loader2, RefreshCw, TestTube, Trash2 } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Switch } from '@/components/ui/switch'
import { canonicalProvider } from '@/lib/api/model-policy'
import type { ApiKeyOut, ProviderOption } from './api-keys-types'
import { OwnServerModelsDialog } from './own-server/own-server-models-dialog'
import { OWN_SERVER_PROVIDER } from './own-server/own-server-types'

type ActiveSource = 'byok' | 'platform' | 'managed' | 'none'

export interface ApiKeyProviderRowProps {
  provider: ProviderOption
  keys: ApiKeyOut[]
  byokOn: boolean
  hasPlatformKey: boolean
  testingKeyId: number | null
  locked?: boolean
  lockedProvider?: string | null
  onToggleByok: (enabled: boolean) => void
  onTest: (id: number) => void
  onDelete: (key: ApiKeyOut) => void
  /** Settings → Models' Replace (PRD-287 §4.5): offered only when given. */
  onReplace?: () => void
  /**
   * Whether the person may manage keys. Without it the row shows the key's state and draws no switch,
   * Test or Delete: the server refuses them. Settings' own list passes nothing: every control stays.
   */
  canManage?: boolean
}

const SOURCE_BADGE: Record<ActiveSource, { label: string; className: string }> = {
  byok: { label: 'Using: Your Key', className: 'bg-info/15 text-info border-info/30' },
  platform: { label: 'Using: Platform Key', className: 'bg-success/15 text-success border-success/30' },
  managed: { label: 'Managed by install policy (workload identity)', className: 'bg-success/15 text-success border-success/30' },
  none: { label: 'No key available', className: 'opacity-50' },
}

/** PRD-285 US-303: a lock on the install's own model server runs on the install's own key, not a workload identity. */
const OWN_SERVER_MANAGED_LABEL = "Managed by install policy (the install's own key)"

function badgeFor(source: ActiveSource, providerValue: string): { label: string; className: string } {
  const badge = SOURCE_BADGE[source]
  return source === 'managed' && providerValue === OWN_SERVER_PROVIDER ? { ...badge, label: OWN_SERVER_MANAGED_LABEL } : badge
}

/** Only an active (validation-passed) key can ever be the one in use. */
function activeSourceFor(
  hasActiveUserKey: boolean,
  byokOn: boolean,
  hasPlatformKey: boolean,
  isManagedByPolicy: boolean,
): ActiveSource {
  if (isManagedByPolicy) return 'managed'
  if (byokOn && hasActiveUserKey) return 'byok'
  if (hasPlatformKey) return 'platform'
  return 'none'
}

export function ApiKeyProviderRow({
  provider,
  keys,
  byokOn,
  hasPlatformKey,
  testingKeyId,
  locked = false,
  lockedProvider = null,
  onToggleByok,
  onTest,
  onDelete,
  onReplace,
  canManage = true,
}: ApiKeyProviderRowProps) {
  const key = keys[0]
  const hasKey = !!key
  const hasActiveUserKey = keys.some((k) => k.is_active)
  const isManagedByPolicy = Boolean(
    locked && lockedProvider && canonicalProvider(provider.value) === canonicalProvider(lockedProvider),
  )
  const activeSource = activeSourceFor(hasActiveUserKey, byokOn, hasPlatformKey, isManagedByPolicy)
  const badge = badgeFor(activeSource, provider.value)
  const testing = hasKey && testingKeyId === key.id
  // Under lock, prevent enabling BYOK overrides while still letting admins switch off stale overrides.
  const toggleDisabled = !hasKey || (locked && !byokOn)

  return (
    <div className="rounded-md border border-border/30 px-3 py-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <span className="text-sm font-medium w-24">{provider.label}</span>
          {canManage && (
            <Switch
              checked={byokOn}
              onCheckedChange={onToggleByok}
              disabled={toggleDisabled}
              aria-label={`Use your ${provider.label} key`}
            />
          )}
          <Badge
            variant={activeSource === 'none' ? 'secondary' : undefined}
            className={`text-xs ${badge.className}`}
          >
            {badge.label}
          </Badge>
        </div>

        {hasKey && (
          <div className="flex items-center gap-2">
            {key.masked_key ? (
              <code className="rounded bg-muted/50 px-2 py-0.5 text-xs font-mono">
                {key.masked_key}
              </code>
            ) : (
              // PRD-285: a key saved with no key (your own model server) has nothing to mask.
              <span className="text-xs text-muted-foreground" data-testid={`key-none-${provider.value}`}>
                No key
              </span>
            )}
            {/* PRD-285 US-303: under a lock the install's list is the only list (the routes answer 422). */}
            {provider.value === OWN_SERVER_PROVIDER && !locked && <OwnServerModelsDialog />}
            {!key.is_active && (
              <Badge
                variant="outline"
                className="text-xs text-warning border-warning/40"
                data-testid={`key-inactive-${provider.value}`}
              >
                Inactive
              </Badge>
            )}
            {canManage && (
              <Button
                variant="ghost"
                size="sm"
                className="h-7 w-7 p-0"
                disabled={testing || locked}
                onClick={() => onTest(key.id)}
                title="Test key"
              >
                {testing ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <TestTube className="h-3.5 w-3.5" />
                )}
              </Button>
            )}
            {onReplace && (
              <Button variant="ghost" size="sm" className="h-7 w-7 p-0" onClick={onReplace} title="Replace key">
                <RefreshCw className="h-3.5 w-3.5" />
              </Button>
            )}
            {canManage && (
              <Button
                variant="ghost"
                size="sm"
                className="h-7 w-7 p-0 text-destructive hover:text-destructive"
                onClick={() => onDelete(key)}
                title="Delete key"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </Button>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
