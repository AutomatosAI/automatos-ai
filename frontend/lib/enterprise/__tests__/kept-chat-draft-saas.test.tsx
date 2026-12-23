/**
 * SaaS kept chat draft tests: verifies useKeptChatDraft is active in SaaS and restores
 * drafts even when Clerk userId resolves asynchronously after the chat box mounts.
 */
import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/lib/edition-name', () => ({ isEnterprise: false, resolveEdition: () => 'saas' }))

import { DRAFT_STORAGE_KEY, keepChatDraft, setDraftOwner, useKeptChatDraft } from '@/lib/enterprise/kept-chat-draft'

const USER_A = 'user_saas_a'
const USER_B = 'user_saas_b'

afterEach(() => {
  window.sessionStorage.clear()
  setDraftOwner(null)
})

describe('useKeptChatDraft (saas)', () => {
  it('restores a kept draft once Clerk userId resolves asynchronously after mount', () => {
    // Save draft while signed in as USER_A
    setDraftOwner(USER_A)
    const beforeExpiry = renderHook(() => useKeptChatDraft('half-written SaaS prompt', vi.fn()))
    keepChatDraft()
    beforeExpiry.unmount()

    // Simulate reload after sign-in: chat box mounts while Clerk is still loading (owner is null)
    setDraftOwner(null)
    const setText = vi.fn()
    renderHook(() => useKeptChatDraft('', setText))
    expect(setText).not.toHaveBeenCalled()

    // Clerk finishes loading and sets owner to USER_A
    act(() => {
      setDraftOwner(USER_A)
    })

    expect(setText).toHaveBeenCalledWith('half-written SaaS prompt')
    expect(window.sessionStorage.getItem(DRAFT_STORAGE_KEY)).toBeNull()
  })

  it('does not restore another user draft when Clerk resolves to a different userId', () => {
    setDraftOwner(USER_A)
    const beforeExpiry = renderHook(() => useKeptChatDraft('private to A', vi.fn()))
    keepChatDraft()
    beforeExpiry.unmount()

    setDraftOwner(null)
    const setText = vi.fn()
    renderHook(() => useKeptChatDraft('', setText))

    act(() => {
      setDraftOwner(USER_B)
    })

    expect(setText).not.toHaveBeenCalled()
    expect(window.sessionStorage.getItem(DRAFT_STORAGE_KEY)).toBeNull()
  })
})
