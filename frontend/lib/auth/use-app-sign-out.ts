'use client'

import { useCallback } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { useClerk } from '@/lib/auth-hooks'
import { clearClientSessionState } from './client-session-cleanup'

export {
  clearClientSessionState,
  resetNonQueryWorkspaceStores,
  WORKSPACE_STORAGE_KEYS,
  type ClientSessionCleanupResult,
} from './client-session-cleanup'

export interface AppSignOutOptions {
  /** Passed to the edition sign-out handler (e.g. Clerk `{ redirectUrl }`). */
  readonly redirectUrl?: string
  /** Restore `last_active_workspace` if the underlying sign-out call fails. */
  readonly restoreWorkspaceOnError?: boolean
}

/**
 * Cross-edition sign-out hook: clears local workspace storage, non-query Zustand
 * workspace stores, step-up markers, kept chat drafts, menus, and React Query caches
 * before delegating to the active edition's sign-out handler.
 */
export function useAppSignOut(): (options?: AppSignOutOptions) => Promise<void> {
  const { signOut } = useClerk()
  const queryClient = useQueryClient()

  return useCallback(
    async (options?: AppSignOutOptions) => {
      const { previousWorkspace } = clearClientSessionState(queryClient)
      try {
        if (options?.redirectUrl) {
          await signOut({ redirectUrl: options.redirectUrl })
        } else {
          await signOut()
        }
      } catch (error) {
        if (options?.restoreWorkspaceOnError && previousWorkspace && typeof window !== 'undefined') {
          try {
            window.localStorage.setItem('last_active_workspace', previousWorkspace)
          } catch {
            // Ignore blocked storage environments.
          }
        }
        throw error
      }
    },
    [queryClient, signOut],
  )
}
