'use client'

/**
 * PRD-315 2.12: tells lib/llm-defaults when it may ask the API for the platform's default model.
 *
 * The signal is the workspace: its provider names one only after a signed-in read of it succeeded,
 * in every edition (hosted, enterprise, and local with no sign-in), and drops it on sign-out. The
 * menu loads on the same signal (components/layout/menu-loader.tsx). With no provider, as on the
 * sign-in pages, nothing is asked.
 */
import { useEffect } from 'react'

import { useWorkspaceOptional } from '@/components/workspace-provider'
import { setPlatformDefaultSession } from '@/lib/llm-defaults'

/** Mounted by MainLayout, around every signed-in page. */
export function useLlmDefaultsLoader(): void {
  const workspaceId = useWorkspaceOptional()?.workspace?.id ?? null

  useEffect(() => {
    setPlatformDefaultSession(workspaceId !== null)
  }, [workspaceId])
}
