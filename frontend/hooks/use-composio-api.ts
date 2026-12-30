/**
 * Composio API Hooks (PRD-36)
 * ===========================
 * 
 * React Query hooks for Composio integration:
 * - OAuth connection handling (the catalogue and the workspace's apps are
 *   read through hooks/use-tools-api.ts)
 */

import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { useAuth } from '@/lib/auth-hooks'
import { apiClient } from '@/lib/api-client'
import type { DisconnectAnswer } from '@/lib/tools/app-types'

function shouldRetry(error: any) {
    const msg = String(error?.message || '')
    if (msg.includes('HTTP 401')) return false
    return true
}

// Types
export interface ComposioConnection {
    app_name: string
    status: string
    connected_at?: string
    connection_id?: string
    scope_tier?: string
}

// ============================================================================
// Connection Management
// ============================================================================

/**
 * Fetch connected apps for the workspace
 */
export function useConnectedApps(opts?: { enabled?: boolean }) {
    const { isLoaded, isSignedIn } = useAuth()
    return useQuery({
        queryKey: ['composio', 'connections'],
        queryFn: async () => {
            const response = await apiClient.get<ComposioConnection[]>('/api/composio/connections')
            return response as ComposioConnection[]
        },
        staleTime: 30 * 1000,
        enabled: (opts?.enabled ?? true) && isLoaded && isSignedIn,
        retry: (failureCount, error) => shouldRetry(error) && failureCount < 1,
        refetchOnWindowFocus: false,
        refetchOnReconnect: false,
    })
}

/**
 * Initiate OAuth connection for an app
 */
export function useInitiateConnection() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: async ({
            appName,
            callbackUrl,
            forceReauth,
            scopeTier,
        }: {
            appName: string
            callbackUrl?: string
            forceReauth?: boolean
            scopeTier?: 'read_only' | 'write_approved' | 'standard'
        }) => {
            const response = await apiClient.post(`/api/composio/connect/${appName}`, {
                callback_url: callbackUrl,
                ...(forceReauth ? { force_reauth: true } : {}),
                ...(scopeTier ? { scope_tier: scopeTier } : {}),
            })
            // apiClient.post() returns parsed JSON directly, not wrapped in { data: ... }
            return response as { redirect_url: string; app_name: string }
        },
        onSuccess: () => {
            // Invalidate connections to refresh after OAuth
            queryClient.invalidateQueries({ queryKey: ['composio', 'connections'] })
        },
    })
}

/**
 * Disconnect an app (PRD-286 R5). A 503 means it was NOT disconnected: the error
 * carries the server's message and nothing is refreshed, so nothing changes on screen.
 * On success the workspace's apps and the catalogue are read again: the app leaves
 * Your apps and is back in the catalogue.
 */
export function useDisconnectApp() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: (appName: string) =>
            apiClient.delete<DisconnectAnswer>(`/api/composio/connections/${encodeURIComponent(appName)}`),
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: ['composio', 'connections'] })
            queryClient.invalidateQueries({ queryKey: ['tools'] })
        },
    })
}
