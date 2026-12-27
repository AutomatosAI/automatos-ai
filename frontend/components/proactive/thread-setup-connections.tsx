'use client'

/**
 * Track B (IDEA-068) — renders `setup_connection@1` guided setup cards under an Auto reply.
 *
 * Uses one shared TanStack Query (`['guided-setup-manifests']`) so reloaded history cards
 * share one cached request, immediately collapse to "Connected" once saved, and avoid flashing a
 * read-only notice before permissions resolve.
 */
import { useCallback } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { SetupConnectionCard } from '@/components/onboarding/setup-connection-card'
import { useCanConnectApps } from '@/components/tools/use-tools-connect'
import { apiClient } from '@/lib/api-client'
import { useAuth } from '@/lib/auth-hooks'
import type { TurnSetupConnection } from '@/types'

const ALIGNED_CLASS = 'max-w-[92%] space-y-2 pl-11'
const QUERY_KEY = ['guided-setup-manifests'] as const

export interface ThreadSetupConnectionsProps {
  readonly setups: readonly TurnSetupConnection[]
  readonly className?: string
}

interface ManifestStatus {
  credential_type: string
  connected: boolean
  connected_slots?: string[]
}

function isSlotConnected(
  manifests: readonly ManifestStatus[] | undefined,
  setup: TurnSetupConnection,
): boolean {
  const entry = (manifests ?? []).find((m) => m.credential_type === setup.credentialType)
  if (!entry) return false
  if (Array.isArray(entry.connected_slots)) {
    const targetSlot = (setup.slotName ?? '').trim() || setup.credentialType
    return entry.connected_slots.includes(targetSlot)
  }
  return entry.connected
}

export function ThreadSetupConnections({ setups, className = ALIGNED_CLASS }: ThreadSetupConnectionsProps) {
  const permission = useCanConnectApps()
  const { isLoaded, isSignedIn } = useAuth()
  const queryClient = useQueryClient()

  const { data, isInitialLoading } = useQuery({
    queryKey: QUERY_KEY,
    queryFn: async () => {
      const res = await apiClient.request<{ manifests?: ManifestStatus[] }>('/api/credentials/guided-setup/manifests')
      return res.manifests ?? []
    },
    enabled: setups.length > 0 && isLoaded && isSignedIn,
    staleTime: 30 * 1000,
    retry: false,
  })

  const handleConnected = useCallback(() => {
    void queryClient.invalidateQueries({ queryKey: QUERY_KEY })
  }, [queryClient])

  if (setups.length === 0) return null
  if (permission === 'unknown' || (isLoaded && isSignedIn && isInitialLoading)) {
    return (
      <div className={className} data-testid="thread-setup-connections-loading">
        <div className="max-w-md rounded-xl border border-border bg-card/40 p-3 text-xs text-muted-foreground">
          Checking connection status…
        </div>
      </div>
    )
  }

  const canManage = permission === 'yes'
  return (
    <div className={className} data-testid="thread-setup-connections">
      {setups.map((setup) => (
        <SetupConnectionCard
          key={`${setup.credentialType}:${setup.slotName ?? ''}`}
          setup={setup}
          canManage={canManage}
          alreadyConnected={isSlotConnected(data, setup)}
          onConnected={handleConnected}
        />
      ))}
    </div>
  )
}
