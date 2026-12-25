/**
 * PRD-315 8.4: Auto's floating widget calls a chat a chat, as the chat page does.
 *
 * The real AutoWidget renders with its data sources stubbed. One chat is open in the session, with no
 * title yet, so the fallback title shows as well.
 */
import React from 'react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

vi.mock('next/navigation', () => ({
  usePathname: () => '/deliverables',
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
}))
vi.mock('framer-motion', () => ({
  motion: { div: ({ children, className }: { children?: React.ReactNode; className?: string }) => <div className={className}>{children}</div> },
  AnimatePresence: ({ children }: { children?: React.ReactNode }) => <>{children}</>,
}))
vi.mock('@/lib/auth-hooks', () => ({ useUser: () => ({ user: null }) }))
vi.mock('@/hooks/use-bug-report-api', () => ({ useSubmitBugReport: () => ({ mutate: vi.fn() }) }))
vi.mock('@/lib/chat/hooks', () => ({
  useChat: () => ({ messages: [], isLoading: false, sendMessage: vi.fn(), stop: vi.fn() }),
}))
vi.mock('@/lib/page-context', () => ({ usePageContext: () => ({ page: 'unknown-page', route: '/deliverables' }) }))
vi.mock('@/contexts/role-context', () => ({ useSystemRole: () => ({ isAdmin: false }) }))
// The messages never arrive: the panel stays on its loading line.
vi.mock('@/lib/chat/api', () => ({
  getChat: vi.fn(() => new Promise(() => {})),
  getChatHistory: vi.fn(() => Promise.resolve([])),
  getChatMessages: vi.fn(() => new Promise(() => {})),
}))
vi.mock('@/hooks/use-chat-session', () => ({ useChatSessionHydration: () => ({ key: 'k', hydrated: true }) }))
vi.mock('@/stores/chat-session-store', async () => {
  const { EMPTY_CHAT_SESSION } = await import('@/lib/chat/chat-session')
  // Stable actions: the widget's effects depend on them.
  const store = {
    session: { ...EMPTY_CHAT_SESSION, activeChatId: 'chat-1', openChatIds: ['chat-1'] },
    openChat: () => {},
    newDraft: () => {},
    closeTab: () => {},
    chatIdAssigned: () => {},
    setTitles: () => {},
  }
  return { useChatSessionStore: (select: (s: typeof store) => unknown) => select(store) }
})

import { AutoWidget } from '@/components/chatbot/chat-widget'

/** The words the widget used for the same thing before. */
const OTHER_WORDS = /\b(thread|conversation)s?\b/i

// The panel is fetched apart from the button: fetched here first, so no test waits for the file.
beforeAll(async () => {
  await import('@/components/chatbot/chat-widget-panel')
})

afterEach(cleanup)

describe("Auto's widget", () => {
  it('says chat in its list, its buttons and its loading line', async () => {
    render(<AutoWidget position="bottom-right" currentPage="dashboard" />)
    fireEvent.click(await screen.findByTitle('Ask Auto'))
    fireEvent.click(await screen.findByTitle('Chats'))

    expect(screen.getByRole('button', { name: 'Close chat Chat' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Close the list of chats' })).toBeInTheDocument()
    expect(screen.getAllByRole('button', { name: 'New chat' })).toHaveLength(2)
    expect(screen.getByText('Opening your chat…')).toBeInTheDocument()
    expect(document.body.textContent).not.toMatch(OTHER_WORDS)
  })
})
