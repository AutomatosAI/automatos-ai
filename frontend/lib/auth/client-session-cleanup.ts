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

/**
 * What lib/theme-host/choice-sync.ts keeps for the tab: a record for each workspace whose theme choice it checked,
 * and the workspace it showed last. Named here too, because that module needs the workspace provider, which needs
 * this one.
 */
const THEME_CHECK_KEY_PREFIX = 'automatos-theme-choice:'
const THEME_WORKSPACE_KEY = 'automatos-theme-choice-workspace'
/** No workspace's id: whoever signs in next reads as coming from another workspace. */
const SIGNED_OUT = 'signed-out'

/**
 * The next sign-in in this tab asks the server for that person's theme. The theme still showing is the last person's:
 * it is neither kept for the next one nor stored as their choice.
 */
function forgetThemeChecks(): void {
  if (typeof window === 'undefined') return
  try {
    const storage = window.sessionStorage
    const keys = Array.from({ length: storage.length }, (_, index) => storage.key(index) ?? '')
    keys.filter((key) => key.startsWith(THEME_CHECK_KEY_PREFIX)).forEach((key) => storage.removeItem(key))
    storage.setItem(THEME_WORKSPACE_KEY, SIGNED_OUT)
  } catch (error) {
    console.warn('[auth] failed to clear the theme checks on sign-out', error)
  }
}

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
  forgetThemeChecks()
  clearStepUpPending()
  forgetChatDraft()
  setDraftOwner(null)
  forgetMenus(queryClient)
  queryClient?.clear()
  return { previousWorkspace }
}
