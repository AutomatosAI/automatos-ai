import React from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const auth = vi.hoisted(() => ({
  signOut: vi.fn(),
}))

vi.mock('@/lib/auth-hooks', () => ({
  useClerk: () => ({ signOut: auth.signOut }),
}))

import { DRAFT_STORAGE_KEY, keepChatDraft, setDraftOwner } from '@/lib/enterprise/kept-chat-draft'
import { STEP_UP_RETURN_STORAGE_KEY, markStepUpPending } from '@/lib/enterprise/step-up-marker'
import { keepMenu, keptMenuKey } from '@/lib/menu/keep'
import { getMenuState, resetMenu, showMenu } from '@/lib/menu/store'
import { CORE_MENU } from '@/lib/menu/__tests__/menu-fixture'
import { useMissionStore } from '@/stores/mission-store'
import { useWorkspaceStore } from '@/stores/workspace-store'
import { useAppSignOut } from '../use-app-sign-out'

afterEach(() => {
  resetMenu()
  window.localStorage.clear()
  window.sessionStorage.clear()
  setDraftOwner(null)
  useWorkspaceStore.getState().clearContext()
  useWorkspaceStore.getState().clearWidgets()
  useMissionStore.getState().setActivePlanningMissionId(null)
  useMissionStore.getState().setSelectedTaskId(null)
  auth.signOut.mockReset()
  vi.restoreAllMocks()
})

describe('useAppSignOut', () => {
  it('runs full client teardown before invoking the edition signOut handler', async () => {
    const order: string[] = []
    auth.signOut.mockImplementation(async () => {
      order.push('signOut')
      expect(window.localStorage.getItem('last_active_workspace')).toBeNull()
      expect(window.localStorage.getItem('last_active_org')).toBeNull()
      expect(window.sessionStorage.getItem(DRAFT_STORAGE_KEY)).toBeNull()
      expect(window.sessionStorage.getItem(STEP_UP_RETURN_STORAGE_KEY)).toBeNull()
      expect(useMissionStore.getState().activePlanningMissionId).toBeNull()
      expect(useMissionStore.getState().selectedTaskId).toBeNull()
    })

    window.localStorage.setItem('last_active_workspace', 'ws-1')
    window.localStorage.setItem('last_active_org', 'org-1')
    keepChatDraft('unsent message', window.sessionStorage, Date.now(), 'user-1')
    setDraftOwner('user-1')
    markStepUpPending({ ownerId: 1, beforeAuthTime: '2026-12-01T00:00:00Z' }, window.sessionStorage, Date.now())
    keepMenu('ws-1', CORE_MENU)
    showMenu(CORE_MENU)
    useMissionStore.getState().setActivePlanningMissionId('mission-9')
    useMissionStore.getState().setSelectedTaskId('task-3')

    const client = new QueryClient()
    client.setQueryData(['workspace', 'ws-1'], { id: 'ws-1' })
    const clearSpy = vi.spyOn(client, 'clear').mockImplementation(() => {
      order.push('queryClient.clear')
    })

    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )
    const { result } = renderHook(() => useAppSignOut(), { wrapper })

    await act(async () => {
      await result.current()
    })

    expect(order).toEqual(['queryClient.clear', 'signOut'])
    expect(clearSpy).toHaveBeenCalledTimes(1)
    expect(window.localStorage.getItem(keptMenuKey('ws-1'))).toBeNull()
    expect(getMenuState()).toEqual({ status: 'loading', menu: null })
  })

  it('forgets which theme choices the tab checked, and keeps what else the session holds', async () => {
    auth.signOut.mockResolvedValueOnce(undefined)
    window.sessionStorage.setItem('automatos-theme-choice:ws-1', 'checked')
    window.sessionStorage.setItem('automatos-theme-choice:ws-2', 'reloaded')
    window.sessionStorage.setItem('automatos-theme-choice-workspace', 'ws-1')
    window.sessionStorage.setItem('another-key', 'kept')

    const client = new QueryClient()
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )
    const { result } = renderHook(() => useAppSignOut(), { wrapper })
    await act(async () => {
      await result.current()
    })

    expect(window.sessionStorage.getItem('automatos-theme-choice:ws-1')).toBeNull()
    expect(window.sessionStorage.getItem('automatos-theme-choice:ws-2')).toBeNull()
    expect(window.sessionStorage.getItem('automatos-theme-choice-workspace')).not.toBe('ws-1')
    expect(window.sessionStorage.getItem('another-key')).toBe('kept')
  })

  it('passes redirectUrl and restores last_active_workspace on error when requested', async () => {
    window.localStorage.setItem('last_active_workspace', 'ws-prev')
    auth.signOut.mockRejectedValueOnce(new Error('network error'))

    const client = new QueryClient()
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )
    const { result } = renderHook(() => useAppSignOut(), { wrapper })

    await expect(
      result.current({ redirectUrl: '/accept-invitation?token=tok', restoreWorkspaceOnError: true }),
    ).rejects.toThrow('network error')

    expect(auth.signOut).toHaveBeenCalledWith({ redirectUrl: '/accept-invitation?token=tok' })
    expect(window.localStorage.getItem('last_active_workspace')).toBe('ws-prev')
  })

  it('stays resilient when localStorage throws during teardown', async () => {
    auth.signOut.mockResolvedValueOnce(undefined)
    vi.spyOn(console, 'warn').mockImplementation(() => {})
    vi.spyOn(Storage.prototype, 'removeItem').mockImplementation(() => {
      throw new DOMException('Blocked', 'SecurityError')
    })

    const client = new QueryClient()
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )
    const { result } = renderHook(() => useAppSignOut(), { wrapper })

    await act(async () => {
      await result.current()
    })

    expect(auth.signOut).toHaveBeenCalledTimes(1)
  })
})
