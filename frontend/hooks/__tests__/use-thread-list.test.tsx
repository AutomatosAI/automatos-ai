/**
 * PRD-315 5.1: the list behind Studio's threads panel and Classic's sidebar. It is read 20 at a time past the
 * first 20, each chat once; a search is the backend's, over every chat; a failed read says so and is offered
 * again. A real QueryClient; the identity, the workspace and the chat routes are stand-ins.
 */
import React from 'react'
import { act, renderHook, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { Chat } from '@/types'

const identity = vi.hoisted(() => ({ user: 'u-a' }))
vi.mock('@/lib/auth-hooks', () => ({ useUser: () => ({ isLoaded: true, isSignedIn: true, user: { id: identity.user } }) }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => null }))
const chatApi = vi.hoisted(() => ({ getChatHistory: vi.fn() }))
vi.mock('@/lib/chat/api', () => chatApi)

import { chatRow, chatRows, chatsBackend } from '@/components/chatbot/threads/__tests__/chats-backend'
import { dropFromThreadLists, renameInThreadLists, THREADS_PER_PAGE, useThreadList } from '../use-thread-list'

function show(words = '', activeChatId: string | null = null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: 60_000 } } })
  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )
  const hook = renderHook((props: { words: string; activeChatId: string | null }) => useThreadList(props.words, props.activeChatId), {
    wrapper,
    initialProps: { words, activeChatId },
  })
  return { client, ...hook }
}

const ids = (chats: readonly Chat[]) => chats.map((chat) => chat.id)

beforeEach(() => {
  window.localStorage.clear()
  identity.user = 'u-a'
  vi.spyOn(console, 'error').mockImplementation(() => {})
})
afterEach(() => {
  vi.restoreAllMocks()
  chatApi.getChatHistory.mockReset()
})

describe('a page at a time', () => {
  it('stops at 20, says there are more, and brings the rest', async () => {
    const rows = chatRows(45)
    chatApi.getChatHistory.mockImplementation(chatsBackend(rows).getChatHistory)
    const { result } = show()

    await waitFor(() => expect(result.current.status).toBe('ready'))
    expect(ids(result.current.chats)).toEqual(ids(rows.slice(0, THREADS_PER_PAGE)))
    expect(result.current.hasMore).toBe(true)

    act(() => result.current.showMore())
    await waitFor(() => expect(result.current.chats).toHaveLength(2 * THREADS_PER_PAGE))
    act(() => result.current.showMore())
    await waitFor(() => expect(ids(result.current.chats)).toEqual(ids(rows)))
    expect(result.current.hasMore).toBe(false)
  })

  it('offers no more when the first 20 are all there are', async () => {
    chatApi.getChatHistory.mockImplementation(chatsBackend(chatRows(THREADS_PER_PAGE)).getChatHistory)
    const { result } = show()
    await waitFor(() => expect(result.current.chats).toHaveLength(THREADS_PER_PAGE))
    expect(result.current.hasMore).toBe(false)
  })

  it('lists a chat once when it comes in two pages', async () => {
    const rows = chatRows(22)
    chatApi.getChatHistory.mockResolvedValueOnce(rows.slice(0, 21)).mockResolvedValueOnce(rows.slice(19))
    const { result } = show()
    await waitFor(() => expect(result.current.hasMore).toBe(true))
    act(() => result.current.showMore())
    await waitFor(() => expect(ids(result.current.chats)).toEqual(ids(rows)))
  })
})

describe('a search', () => {
  it('asks the backend, so it finds a chat past the first 20', async () => {
    chatApi.getChatHistory.mockImplementation(chatsBackend([...chatRows(45), chatRow('old', 'The winter budget')]).getChatHistory)
    const { result, rerender } = show()
    await waitFor(() => expect(result.current.status).toBe('ready'))
    expect(ids(result.current.chats)).not.toContain('old')

    rerender({ words: 'budget', activeChatId: null })
    await waitFor(() => expect(ids(result.current.chats)).toEqual(['old']))
    expect(chatApi.getChatHistory).toHaveBeenLastCalledWith(THREADS_PER_PAGE + 1, undefined, 'budget')
  })
})

describe('a read that fails', () => {
  it('says the first one failed, and Retry asks again', async () => {
    chatApi.getChatHistory.mockRejectedValueOnce(new Error('network down')).mockResolvedValue(chatRows(1))
    const { result } = show()
    await waitFor(() => expect(result.current.status).toBe('failed'))
    act(() => result.current.retry())
    await waitFor(() => expect(result.current.chats).toHaveLength(1))
    expect(result.current.stale).toBe(false)
  })

  it('keeps what was read when a later one fails, and says so', async () => {
    const backend = chatsBackend(chatRows(25))
    chatApi.getChatHistory.mockImplementationOnce(backend.getChatHistory).mockRejectedValueOnce(new Error('network down'))
    const { result } = show()
    await waitFor(() => expect(result.current.hasMore).toBe(true))
    act(() => result.current.showMore())
    await waitFor(() => expect(result.current.stale).toBe(true))
    expect(result.current.chats).toHaveLength(THREADS_PER_PAGE)

    chatApi.getChatHistory.mockImplementation(backend.getChatHistory)
    act(() => result.current.retry())
    await waitFor(() => expect(result.current.stale).toBe(false))
    expect(result.current.hasMore).toBe(true)
  })
})

describe('keeping up', () => {
  it('asks again when another chat is on screen, so a new one joins the list', async () => {
    const backend = chatsBackend(chatRows(2))
    chatApi.getChatHistory.mockImplementation(backend.getChatHistory)
    const { result, rerender } = show('', 'chat-1')
    await waitFor(() => expect(result.current.chats).toHaveLength(2))
    backend.addAtTop(chatRow('new', 'Just started'))
    rerender({ words: '', activeChatId: 'new' })
    await waitFor(() => expect(ids(result.current.chats)).toEqual(['new', 'chat-1', 'chat-2']))
  })

  it('never shows one person the chats of the last', async () => {
    chatApi.getChatHistory.mockResolvedValueOnce([chatRow('a', 'Theirs')]).mockReturnValue(new Promise<Chat[]>(() => undefined))
    const { result, rerender } = show()
    await waitFor(() => expect(ids(result.current.chats)).toEqual(['a']))
    identity.user = 'u-b'
    rerender({ words: '', activeChatId: null })
    expect(result.current.status).toBe('loading')
    expect(result.current.chats).toEqual([])
  })

  it('shows a rename and a delete at once, in every page', async () => {
    chatApi.getChatHistory.mockImplementation(chatsBackend(chatRows(25)).getChatHistory)
    const { client, result } = show()
    await waitFor(() => expect(result.current.hasMore).toBe(true))
    act(() => result.current.showMore())
    await waitFor(() => expect(result.current.chats).toHaveLength(25))

    chatApi.getChatHistory.mockReturnValue(new Promise<Chat[]>(() => undefined)) // the read that follows has not answered
    act(() => renameInThreadLists(client, 'chat-24', 'Renamed'))
    await waitFor(() => expect(result.current.chats[23].title).toBe('Renamed'))
    act(() => dropFromThreadLists(client, 'chat-2'))
    await waitFor(() => expect(result.current.chats).toHaveLength(24))
    expect(ids(result.current.chats)).not.toContain('chat-2')
  })
})
