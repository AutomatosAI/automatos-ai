/**
 * PRD-288 §9.4 — the profile menu's Logout forgets the kept menus (localStorage, the menu store and
 * the cached `['menu']` queries) before it signs out.
 *
 * Radix's dropdown needs pointer and layout support jsdom lacks, so it is stood in for by plain
 * elements: Item calls its onSelect when clicked.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const auth = vi.hoisted(() => {
  const signOut = vi.fn()
  return {
    signOut,
    router: { push: vi.fn() },
    // One stable object each: a fresh one per render would loop effects.
    clerk: { signOut: (...args: unknown[]) => signOut(...args) },
    userState: {
      isLoaded: true,
      user: { fullName: 'Ada Example', imageUrl: null, primaryEmailAddress: { emailAddress: 'ada@example.test' } },
    },
  }
})

vi.mock('next/navigation', () => ({ useRouter: () => auth.router }))
vi.mock('@/lib/auth-hooks', () => ({ useUser: () => auth.userState, useClerk: () => auth.clerk }))
vi.mock('@radix-ui/react-dropdown-menu', () => {
  const Pass = ({ children }: { children?: ReactNode }) => <div>{children}</div>
  return {
    Root: Pass,
    Trigger: Pass,
    Portal: Pass,
    Content: Pass,
    Separator: () => <hr />,
    Item: ({ children, onSelect }: { children?: ReactNode; onSelect?: () => void }) => (
      <button type="button" onClick={() => onSelect?.()}>
        {children}
      </button>
    ),
  }
})

import { ProfileMenu } from '../profile-menu'
import { DRAFT_STORAGE_KEY, keepChatDraft, setDraftOwner } from '@/lib/enterprise/kept-chat-draft'
import { STEP_UP_RETURN_STORAGE_KEY, markStepUpPending } from '@/lib/enterprise/step-up-marker'
import { keepMenu, keptMenuKey } from '@/lib/menu/keep'
import { getMenuState, resetMenu, showMenu } from '@/lib/menu/store'
import { CORE_MENU } from '@/lib/menu/__tests__/menu-fixture'
import { useMissionStore } from '@/stores/mission-store'

afterEach(() => {
  cleanup()
  resetMenu()
  window.localStorage.clear()
  window.sessionStorage.clear()
  setDraftOwner(null)
  auth.signOut.mockReset()
  auth.router.push.mockReset()
  vi.restoreAllMocks()
})

describe('Profile and Settings (PRD-293 §4.3)', () => {
  function renderMenu() {
    render(
      <QueryClientProvider client={new QueryClient()}>
        <ProfileMenu />
      </QueryClientProvider>,
    )
  }

  it('opens Settings → Profile at its own address', () => {
    renderMenu()
    fireEvent.click(screen.getByRole('button', { name: /^Profile$/ }))
    expect(auth.router.push).toHaveBeenCalledWith('/settings/profile')
  })

  it('opens Settings, which shows the first section the person has', () => {
    renderMenu()
    fireEvent.click(screen.getByRole('button', { name: /^Settings$/ }))
    expect(auth.router.push).toHaveBeenCalledWith('/settings')
  })
})

describe('Logout', () => {
  it('forgets every kept menu, the menu store and the cached menus, then signs out', async () => {
    auth.signOut.mockResolvedValue(undefined)
    keepMenu('ws-1', CORE_MENU)
    keepMenu('ws-2', CORE_MENU)
    showMenu(CORE_MENU)
    const client = new QueryClient()
    client.setQueryData(['menu', 'ws-1'], CORE_MENU)
    render(
      <QueryClientProvider client={client}>
        <ProfileMenu />
      </QueryClientProvider>,
    )

    fireEvent.click(screen.getByRole('button', { name: /Logout/ }))

    await waitFor(() => expect(auth.signOut).toHaveBeenCalledTimes(1))
    expect(window.localStorage.getItem(keptMenuKey('ws-1'))).toBeNull()
    expect(window.localStorage.getItem(keptMenuKey('ws-2'))).toBeNull()
    expect(getMenuState()).toEqual({ status: 'loading', menu: null })
    expect(client.getQueryData(['menu', 'ws-1'])).toBeUndefined()
    await waitFor(() => expect(auth.router.push).toHaveBeenCalledWith('/'))
  })

  it('succeeds when localStorage.removeItem throws, clears all React Query caches, and forgets kept chat draft', async () => {
    auth.signOut.mockResolvedValue(undefined)
    vi.spyOn(console, 'warn').mockImplementation(() => {})
    keepChatDraft('secret draft', window.sessionStorage, Date.now(), 'user_1')
    setDraftOwner('user_1')

    const client = new QueryClient()
    client.setQueryData(['workspace', 'ws-1'], { id: 'ws-1' })
    client.setQueryData(['agents'], [{ id: 'a-1' }])
    const clearSpy = vi.spyOn(client, 'clear')

    vi.spyOn(Storage.prototype, 'removeItem').mockImplementation(() => {
      throw new DOMException('Storage disabled', 'SecurityError')
    })

    render(
      <QueryClientProvider client={client}>
        <ProfileMenu />
      </QueryClientProvider>,
    )

    fireEvent.click(screen.getByRole('button', { name: /Logout/ }))

    await waitFor(() => expect(auth.signOut).toHaveBeenCalledTimes(1))
    expect(clearSpy).toHaveBeenCalledTimes(1)
    expect(client.getQueryData(['workspace', 'ws-1'])).toBeUndefined()
    expect(client.getQueryData(['agents'])).toBeUndefined()
    await waitFor(() => expect(auth.router.push).toHaveBeenCalledWith('/'))
  })

  it('removes kept chat draft, step-up marker, and non-query Zustand workspace stores on sign-out', async () => {
    auth.signOut.mockResolvedValue(undefined)
    keepChatDraft('draft to forget', window.sessionStorage, Date.now(), 'user_1')
    setDraftOwner('user_1')
    markStepUpPending({ ownerId: 1, beforeAuthTime: '2026-12-01T00:00:00Z' }, window.sessionStorage, Date.now())
    useMissionStore.getState().setActivePlanningMissionId('mission-42')
    useMissionStore.getState().setSelectedTaskId('task-7')

    render(
      <QueryClientProvider client={new QueryClient()}>
        <ProfileMenu />
      </QueryClientProvider>,
    )

    fireEvent.click(screen.getByRole('button', { name: /Logout/ }))

    await waitFor(() => expect(auth.signOut).toHaveBeenCalledTimes(1))
    expect(window.sessionStorage.getItem(DRAFT_STORAGE_KEY)).toBeNull()
    expect(window.sessionStorage.getItem(STEP_UP_RETURN_STORAGE_KEY)).toBeNull()
    expect(useMissionStore.getState().activePlanningMissionId).toBeNull()
    expect(useMissionStore.getState().selectedTaskId).toBeNull()
  })
})
