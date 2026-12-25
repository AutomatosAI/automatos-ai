import type { QueryClient } from '@tanstack/react-query'
import { forgetChatDraft, setDraftOwner } from '@/lib/enterprise/kept-chat-draft'
import { clearStepUpPending } from '@/lib/enterprise/step-up-marker'
import { forgetMenus } from '@/lib/menu/forget'
import { cancelPendingChatSessionSave } from '@/stores/chat-session-store'
import { useDiscussionStore } from '@/stores/discussion-store'
import { useMissionStore } from '@/stores/mission-store'
import { useWorkspaceStore } from '@/stores/workspace-store'

/** Keys stored in localStorage about which workspace/org a user last opened. */
export const WORKSPACE_STORAGE_KEYS: readonly string[] = ['last_active_workspace', 'last_active_org']

export function resetNonQueryWorkspaceStores(): void {
  cancelPendingChatSessionSave()
  useDiscussionStore.getState().end()
  const wsStore = useWorkspaceStore.getState()
  wsStore.clearWidgets()
  wsStore.clearContext()
  const missionStore = useMissionStore.getState()
  missionStore.setActivePlanningMissionId(null)
  missionStore.forgetChatMissions()
  missionStore.setSelectedTaskId(null)
  missionStore.clearTaskFeedback()
}

export interface ClientSessionCleanupResult {
  readonly previousWorkspace: string | null
}

/**
 * Shared client-side session teardown invoked before SaaS and Enterprise sign-out.
 * Keeps no Clerk imports so Enterprise bundles can call it without pulling in `@clerk/*`.
 */
export function clearClientSessionState(queryClient?: QueryClient): ClientSessionCleanupResult {
  let previousWorkspace: string | null = null
  if (typeof window !== 'undefined') {
    try {
      previousWorkspace = window.localStorage.getItem('last_active_workspace')
      for (const key of WORKSPACE_STORAGE_KEYS) {
        window.localStorage.removeItem(key)
      }
    } catch (error) {
      console.warn('[auth] failed to clear workspace storage on sign-out', error)
    }
  }
  resetNonQueryWorkspaceStores()
  clearStepUpPending()
  forgetChatDraft()
  setDraftOwner(null)
  forgetMenus(queryClient)
  queryClient?.clear()
  return { previousWorkspace }
}
