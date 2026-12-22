import { QueryClient } from '@tanstack/react-query'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { clearClientSessionState } from '@/lib/auth/clear-client-session'
import { DRAFT_STORAGE_KEY, keepChatDraft, setDraftOwner } from '@/lib/enterprise/kept-chat-draft'
import { keepMenu, keptMenuKey } from '@/lib/menu/keep'
import { getMenuState, resetMenu, showMenu } from '@/lib/menu/store'
import { CORE_MENU } from '@/lib/menu/__tests__/menu-fixture'
import { useDiscussionStore } from '@/stores/discussion-store'
import { useMissionStore } from '@/stores/mission-store'
import { useWorkspaceStore } from '@/stores/workspace-store'

afterEach(() => {
  resetMenu()
  window.localStorage.clear()
  window.sessionStorage.clear()
  setDraftOwner(null)
  vi.restoreAllMocks()
})

describe('clearClientSessionState', () => {
  it('clears storage keys, Zustand workspace/mission/discussion stores, chat draft, menus, and React Query cache', () => {
    window.localStorage.setItem('last_active_workspace', 'ws-1')
    window.localStorage.setItem('last_active_org', 'org-1')
    keepMenu('ws-1', CORE_MENU)
    showMenu(CORE_MENU)
    keepChatDraft('unsent message', window.sessionStorage, Date.now(), 'user_1')
    setDraftOwner('user_1')

    useWorkspaceStore.setState({ widgetIds: ['w-1'], widgetsInContext: ['w-1'] })
    useMissionStore.getState().setActivePlanningMissionId('mission-1')
    useMissionStore.getState().setSelectedTaskId('task-1')
    useDiscussionStore.getState().adopt('chat-1')

    const queryClient = new QueryClient()
    queryClient.setQueryData(['workspace', 'ws-1'], { id: 'ws-1' })

    clearClientSessionState(queryClient)

    expect(window.localStorage.getItem('last_active_workspace')).toBeNull()
    expect(window.localStorage.getItem('last_active_org')).toBeNull()
    expect(window.localStorage.getItem(keptMenuKey('ws-1'))).toBeNull()
    expect(window.sessionStorage.getItem(DRAFT_STORAGE_KEY)).toBeNull()
    expect(getMenuState()).toEqual({ status: 'loading', menu: null })
    expect(queryClient.getQueryData(['workspace', 'ws-1'])).toBeUndefined()
    expect(useWorkspaceStore.getState().widgetIds).toEqual([])
    expect(useWorkspaceStore.getState().widgetsInContext).toEqual([])
    expect(useMissionStore.getState().activePlanningMissionId).toBeNull()
    expect(useMissionStore.getState().selectedTaskId).toBeNull()
    expect(useDiscussionStore.getState().chatId).toBeNull()
    expect(useDiscussionStore.getState().discussion).toBeNull()
  })

  it('does not throw when localStorage.removeItem fails in restricted environments', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {})
    vi.spyOn(Storage.prototype, 'removeItem').mockImplementation(() => {
      throw new DOMException('Storage disabled', 'SecurityError')
    })
    useMissionStore.getState().setActivePlanningMissionId('mission-2')
    const queryClient = new QueryClient()
    queryClient.setQueryData(['agents'], [{ id: 'a-1' }])

    expect(() => clearClientSessionState(queryClient)).not.toThrow()
    expect(warnSpy).toHaveBeenCalled()
    expect(useMissionStore.getState().activePlanningMissionId).toBeNull()
    expect(queryClient.getQueryData(['agents'])).toBeUndefined()
  })
})
