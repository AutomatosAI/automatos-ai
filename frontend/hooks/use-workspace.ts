'use client'

import { useWorkspaceOptional } from '@/components/workspace-provider'
import { useAuth } from '@/lib/auth-hooks'

const WORKSPACE_FAILED = 'Failed to load workspace configuration'

export interface CurrentWorkspaceId {
    readonly workspaceId: string | null
    readonly loading: boolean
    readonly error: string | null
}

/**
 * The current workspace's id, as WorkspaceProvider holds it: it asks for nothing itself, and it follows a switch.
 *
 * `loading` is true only until there is a first answer. The provider reads the workspace again after some saves, and a
 * page must not go back to its loading state then. It also covers the moment between the sign-in being known and the
 * provider asking. A signed-out visitor (the public Marketplace) has no workspace and is not loading.
 */
export function useWorkspace(): CurrentWorkspaceId {
    const context = useWorkspaceOptional()
    const { isLoaded, isSignedIn } = useAuth()
    const workspaceId = context?.workspace?.id ?? null
    if (context === null || workspaceId !== null) return { workspaceId, loading: false, error: null }

    const error = context.error ? WORKSPACE_FAILED : null
    const waitingForAnswer = context.isLoading || (Boolean(isSignedIn) && error === null)
    return { workspaceId, loading: !isLoaded || waitingForAnswer, error }
}
