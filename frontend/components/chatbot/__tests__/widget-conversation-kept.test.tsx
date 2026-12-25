/**
 * Auto's floating panel keeps what is on screen: a new chat that gets its name stays the same conversation, a chat that
 * cannot be read keeps its tab and offers Retry, and a bug report being written survives closing the panel.
 *
 * The widget and the session store are real; the chat hook is a stand-in whose first reply names the chat on demand.
 */
import React from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

const turn = vi.hoisted(() => ({ named: (_chatId: string) => {} }))
vi.mock('next/navigation', () => ({
  usePathname: () => '/agents',
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
}))
vi.mock('framer-motion', () => ({
  motion: { div: ({ children, className }: { children?: React.ReactNode; className?: string }) => <div className={className}>{children}</div> },
  AnimatePresence: ({ children }: { children?: React.ReactNode }) => <>{children}</>,
}))
vi.mock('@/lib/auth-hooks', () => ({ useUser: () => ({ user: null }) }))
const reports = vi.hoisted(() => ({ mutate: vi.fn() }))
vi.mock('@/hooks/use-bug-report-api', () => ({ useSubmitBugReport: () => reports }))
vi.mock('@/lib/chat/hooks', () => ({
  useChat: ({ id, onChatIdUpdate }: { id: string; onChatIdUpdate: (chatId: string) => void }) => {
    turn.named = onChatIdUpdate
    return { messages: [{ id: 'm1', role: 'assistant', content: `In chat "${id}"` }], isLoading: false, sendMessage: vi.fn(), stop: vi.fn() }
  },
}))
vi.mock('@/lib/page-context', () => ({ usePageContext: () => ({ page: 'unknown-page', route: '/agents' }) }))
vi.mock('@/contexts/role-context', () => ({ useSystemRole: () => ({ isAdmin: false }) }))
const api = vi.hoisted(() => ({ getChat: vi.fn(), getChatHistory: vi.fn(), getChatMessages: vi.fn() }))
vi.mock('@/lib/chat/api', () => api)
vi.mock('@/hooks/use-chat-session', () => ({ useChatSessionHydration: () => ({ key: 'k', hydrated: true }) }))

import { AutoWidget } from '@/components/chatbot/chat-widget'
import { EMPTY_CHAT_SESSION, withChatOpened, withDraft } from '@/lib/chat/chat-session'
import { useChatSessionStore } from '@/stores/chat-session-store'

const session = () => useChatSessionStore.getState().session
const box = () => screen.findByPlaceholderText('Ask Auto anything...')

async function openPanel() {
  render(<QueryClientProvider client={new QueryClient()}><AutoWidget currentPage="agents" /></QueryClientProvider>)
  fireEvent.click(screen.getByRole('button', { name: 'Ask Auto' }))
  await screen.findByRole('tab', { name: 'Report Bug' })
}

// The panel is fetched apart from the button: fetched here first, so no test waits for the file.
beforeAll(async () => {
  await import('@/components/chatbot/chat-widget-panel')
})

beforeEach(() => {
  vi.clearAllMocks()
  api.getChatHistory.mockResolvedValue([])
  api.getChat.mockImplementation(async (id: string) => ({ id, title: `Chat ${id}` }))
  api.getChatMessages.mockResolvedValue([])
  useChatSessionStore.setState({ key: null, hydrated: true, session: withDraft(EMPTY_CHAT_SESSION, 1) })
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe("the conversation in Auto's floating panel", () => {
  it('stays on screen when its first reply names it: the words being typed are kept and nothing is read again', async () => {
    await openPanel()
    const input = await box()
    fireEvent.change(input, { target: { value: 'and one more thing' } })

    act(() => turn.named('named'))

    expect(await screen.findByText('In chat "named"')).toBeInTheDocument()
    expect(await box()).toBe(input)
    expect(input).toHaveValue('and one more thing')
    expect(session()).toMatchObject({ activeChatId: 'named', openChatIds: ['named'] })
    expect(api.getChatMessages).not.toHaveBeenCalled()
  })

  it('takes the title its first message gave it, without the list of chats being opened', async () => {
    await openPanel()
    await box()
    expect(screen.getByTitle('Chats')).toHaveTextContent('New chat')

    api.getChatHistory.mockResolvedValue([{ id: 'named', title: 'Plan the launch', updatedAt: '2026-09-07T10:00:00Z' }])
    act(() => turn.named('named'))
    await waitFor(() => expect(screen.getByTitle('Chats')).toHaveTextContent('Plan the launch'))
    // Once as the panel opened, once for the new chat.
    expect(api.getChatHistory).toHaveBeenCalledTimes(2)
  })

  it('gives way to the chat that is opened next', async () => {
    await openPanel()
    act(() => turn.named('named'))
    act(() => useChatSessionStore.getState().openChat('other'))
    expect(await screen.findByText('In chat "other"')).toBeInTheDocument()
    expect(api.getChatMessages.mock.calls).toEqual([['other']])
  })

  it('that cannot be read keeps its tab, and Retry opens it', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    useChatSessionStore.setState({ session: withChatOpened(EMPTY_CHAT_SESSION, 'c1', 1) })
    api.getChat.mockRejectedValueOnce(new TypeError('Failed to fetch'))
    await openPanel()

    const retry = await screen.findByRole('button', { name: 'Retry' })
    expect(session().openChatIds).toEqual(['c1'])
    fireEvent.click(retry)
    expect(await screen.findByText('In chat "c1"')).toBeInTheDocument()
  })

  it('that is gone loses its tab', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    useChatSessionStore.setState({ session: withChatOpened(EMPTY_CHAT_SESSION, 'gone', 1) })
    api.getChat.mockRejectedValue(Object.assign(new Error('HTTP 404'), { status: 404 }))
    await openPanel()
    await waitFor(() => expect(session().openChatIds).toEqual([]))
    expect(await screen.findByText('In chat ""')).toBeInTheDocument()
  })
})

describe("the bug report in Auto's floating panel", () => {
  it('is sent with the page and the errors logged on it, and says how it went', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    await openPanel()
    console.error('Loading failed:', new Error('no answer'))
    fireEvent.mouseDown(screen.getByRole('tab', { name: 'Report Bug' }))
    fireEvent.change(await screen.findByLabelText('Title'), { target: { value: ' The list is empty ' } })
    fireEvent.change(screen.getByLabelText('Description'), { target: { value: 'After a reload' } })
    fireEvent.click(screen.getByRole('button', { name: 'Submit Bug Report' }))

    const [request, answers] = reports.mutate.mock.calls[0]
    expect(request).toMatchObject({ title: 'The list is empty', description: 'After a reload', severity: 'Minor', category: 'Other' })
    expect(request.context.page).toBe('agents')
    expect(request.context.console_errors.join()).toContain('no answer')
    expect(screen.getByLabelText('Title')).toBeDisabled()

    act(() => answers.onError(new Error('The tracker did not answer')))
    expect(screen.getByText('The tracker did not answer')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(screen.getByLabelText('Title')).toHaveValue(' The list is empty ')
  })

  it('keeps what was written, and its tab, when the panel is closed and opened again', async () => {
    await openPanel()
    // Radix changes tab on mousedown.
    fireEvent.mouseDown(screen.getByRole('tab', { name: 'Report Bug' }))
    fireEvent.change(await screen.findByLabelText('Title'), { target: { value: 'The list is empty' } })

    fireEvent.click(screen.getByRole('button', { name: 'Close chat widget' }))
    expect(screen.queryByLabelText('Title')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Ask Auto' }))
    expect(await screen.findByLabelText('Title')).toHaveValue('The list is empty')
  })
})
