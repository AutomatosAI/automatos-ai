import type { QueryClient } from '@tanstack/react-query'
import { resetNonQueryWorkspaceStores } from '@/components/workspace-provider'
import { forgetChatDraft, setDraftOwner } from '@/lib/enterprise/kept-chat-draft'
import { forgetMenus } from '@/lib/menu/forget'

/**
 * Clears client-side session, workspace, draft, menu, and React Query state before sign-out.
 * Safe in restricted storage environments where `localStorage.removeItem` throws.
 */
export function clearClientSessionState(queryClient: QueryClient): void {
  try {
    localStorage.removeItem('last_active_workspace')
    localStorage.removeItem('last_active_org')
  } catch (error) {
    console.warn('[auth] failed to clear workspace storage on sign-out', error)
  }
  resetNonQueryWorkspaceStores()
  forgetChatDraft()
  setDraftOwner(null)
  forgetMenus(queryClient)
  queryClient.clear()
}
