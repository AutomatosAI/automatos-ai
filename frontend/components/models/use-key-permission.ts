'use client'

/**
 * PRD-287 §4.4 — may this person add a key from the popup?
 *
 * - `yes`: an owner or admin of the workspace (`workspace:manage`, the key routes' permission).
 * - `no`: anyone else; they read "Ask an owner or admin to add a key".
 * - `unknown`: the workspace or the provider registry is still loading, so an owner never reads
 *   the ask line first (the tools picker's `connectPermission` is the precedent).
 * - `install`: the install keeps keys to itself (`workspace_keys` off, D14): nobody is offered a
 *   key or told to ask for one; the server's reason says who sets the keys.
 */
import { useEffect, useState } from 'react'

import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import { useWorkspace } from '@/components/workspace-provider'
import type { Workspace } from '@/components/workspace-provider'
import { loadProviderRegistry, workspaceKeysAllowed } from '@/hooks/use-provider-registry'

export type KeyPermission = 'yes' | 'no' | 'unknown' | 'install'

/** The permission from the workspace's role and the registry's `workspace_keys` (null while it loads). */
export function keyPermission(
  role: Workspace['role'] | undefined,
  loading: boolean,
  workspaceKeys: boolean | null,
): KeyPermission {
  if (workspaceKeys === false) return 'install'
  if (loading || workspaceKeys === null) return 'unknown'
  return isWorkspaceManager(role) ? 'yes' : 'no'
}

/** Whether a workspace may keep a key of its own on this install; null until the registry answers. */
export function useWorkspaceKeysAllowed(): boolean | null {
  const [allowed, setAllowed] = useState<boolean | null>(null)
  useEffect(() => {
    let cancelled = false
    loadProviderRegistry().then((registry) => {
      if (!cancelled) setAllowed(workspaceKeysAllowed(registry))
    })
    return () => {
      cancelled = true
    }
  }, [])
  return allowed
}

export function useKeyPermission(): KeyPermission {
  const { workspace, isLoading } = useWorkspace()
  const workspaceKeys = useWorkspaceKeysAllowed()
  return keyPermission(workspace?.role, isLoading, workspaceKeys)
}
