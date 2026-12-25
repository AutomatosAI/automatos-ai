/**
 * PRD-237 S2 — the chat page resumes the active conversation.
 *
 * Heavy children are stubbed; the session store and its model are real, so
 * these prove the wiring: stored pointer → that chat; stored draft → a new
 * chat with no fetch; nothing stored → the most recent conversation; a deep
 * link wins and is then dropped from the URL; a reply still in flight
 * server-side reaches <Chat> as `initialAwaitingReply`; a new chat that gets
 * its name stays the same chat on screen; a chat that cannot be read keeps its
 * tab, and only one that is gone loses it.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { act, render, screen, cleanup, waitFor, fireEvent } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'

const nav = vi.hoisted(() => ({ search: '', push: vi.fn(), replace: vi.fn(), isMobile: false, isStudio: false }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push, replace: nav.replace }),
  useSearchParams: () => new URLSearchParams(nav.search),
  usePathname: () => '/chat',
}))
vi.mock('@/components/layout/main-layout', () => ({
  MainLayout: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
}))
vi.mock('@/hooks/use-page-api', () => ({ usePageAPI: () => {} }))
vi.mock('@/hooks/use-mobile', () => ({ useIsMobile: () => nav.isMobile, useIsTabletOrBelow: () => nav.isMobile }))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => nav.isStudio }))
// PRD-244 D5: the Auto now rail/pill read the floor through react-query hooks — not this test's concern.
vi.mock('@/components/chatbot/auto-now-rail', () => ({ AutoNowRail: () => null }))
vi.mock('@/components/chatbot/auto-now-pill', () => ({ AutoNowPill: () => null }))
vi.mock('@/hooks/use-auto-now', () => ({ useAutoNowOpen: () => [false, () => {}] }))
vi.mock('@/components/chatbot/sidebar', () => ({
  AppSidebar: ({
    onChatSelect,
    onNewChat,
  }: {
    onChatSelect?: (chat: Record<string, unknown>, messages: unknown[]) => void
    onNewChat?: () => void
  }) => (
    <div data-testid="history">
      <button
        type="button"
        onClick={() =>
          onChatSelect?.(
            {
              id: 'c-pick',
              userId: 'u-1',
              title: 'Picked chat',
              createdAt: '2026-09-07T10:00:00Z',
              updatedAt: '2026-09-07T10:00:00Z',
              visibility: 'private',
            },
            [],
          )
        }
      >
        Pick chat
      </button>
      <button type="button" onClick={onNewChat}>
        Start new chat
      </button>
    </div>
  ),
}))
vi.mock('@/components/chatbot/studio-chat-shell', () => ({
  StudioChatShell: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
}))
vi.mock('@/components/chatbot/chat', () => ({
  // Its first turn's stream names it; the words in its box are its own state, lost if it is drawn anew.
  Chat: (props: {
    id: string
    initialMessages?: unknown[]
    initialAwaitingReply?: boolean
    onChatIdAssigned: (chatId: string) => void
  }) => (
    <div
      data-testid="chat"
      data-id={props.id}
      data-count={props.initialMessages?.length ?? 0}
      data-awaiting={String(Boolean(props.initialAwaitingReply))}
    >
      <textarea aria-label="Message" />
      <button type="button" onClick={() => props.onChatIdAssigned('named')}>
        The reply names the chat
      </button>
    </div>
  ),
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1' }, isLoading: false }),
}))
vi.mock('@/lib/auth-hooks', () => ({
  useUser: () => ({ user: { id: 'u-1' }, isLoaded: true }),
  useAuth: () => ({ isLoaded: true, getToken: async () => null }),
}))
const api = vi.hoisted(() => ({
  getChat: vi.fn(),
  getChatMessages: vi.fn(),
  getChatHistory: vi.fn(),
  getChatSession: vi.fn(),
  putChatSession: vi.fn(),
  cancelChatTurn: vi.fn(),
}))
vi.mock('@/lib/chat/api', () => api)

import ChatPage from '@/app/chat/page'
import { resetNonQueryWorkspaceStores } from '@/lib/auth/client-session-cleanup'
import { EMPTY_CHAT_SESSION, chatSessionKey, saveChatSession, withChatOpened, withDraft } from '@/lib/chat/chat-session'
import { autoThreadQueryKey } from '@/components/proactive/use-auto-thread'
import { useChatSessionStore } from '@/stores/chat-session-store'
import { useMissionStore } from '@/stores/mission-store'

const KEY = chatSessionKey('ws-1', 'u-1')
/** An answer the API client throws for: the status is on the error. */
const refused = (status: number) => Object.assign(new Error(`HTTP ${status}`), { status })
const session = () => useChatSessionStore.getState().session
const row = (id: string, extra: Record<string, unknown> = {}) => ({
  id,
  userId: 'u-1',
  title: `Chat ${id}`,
  createdAt: '2026-09-07T10:00:00Z',
  updatedAt: '2026-09-07T10:00:00Z',
  visibility: 'private',
  ...extra,
})

function renderPage(queryClient = new QueryClient()) {
  const page = () => (
    <QueryClientProvider client={queryClient}>
      <ChatPage />
    </QueryClientProvider>
  )
  const { rerender, unmount } = render(page())
  return { redraw: () => rerender(page()), unmount }
}

beforeEach(() => {
  localStorage.clear()
  vi.clearAllMocks()
  nav.search = ''
  nav.isMobile = false
  nav.isStudio = false
  useMissionStore.setState({ activePlanningMissionId: null, chatMissions: {} })
  useChatSessionStore.setState({ key: null, hydrated: false, session: EMPTY_CHAT_SESSION })
  api.getChatSession.mockResolvedValue({ activeChatId: null, draftOpen: false, openChatIds: [], lastReadAt: {}, updatedAt: null })
  api.putChatSession.mockResolvedValue(undefined)
  api.getChatHistory.mockResolvedValue([])
  api.getChat.mockImplementation(async (id: string) => row(id))
  api.getChatMessages.mockResolvedValue([{ id: 'm1', role: 'user', content: 'hi', parts: [] }])
})

afterEach(cleanup)

describe('ChatPage resume', () => {
  it('reopens the stored active conversation with its messages', async () => {
    saveChatSession(KEY, withChatOpened(EMPTY_CHAT_SESSION, 'c1', Date.now()))
    renderPage()
    const chat = await screen.findByTestId('chat')
    await waitFor(() => expect(chat).toHaveAttribute('data-id', 'c1'))
    expect(chat).toHaveAttribute('data-count', '1')
    expect(api.getChat).toHaveBeenCalledWith('c1')
    expect(api.getChatMessages).toHaveBeenCalledWith('c1')
    expect(api.getChatHistory).not.toHaveBeenCalledWith(1)
  })

  it('a stored draft (New Chat, then reload) stays a new chat — nothing fetched', async () => {
    saveChatSession(KEY, withDraft(withChatOpened(EMPTY_CHAT_SESSION, 'c1', 1), 2))
    renderPage()
    const chat = await screen.findByTestId('chat')
    expect(chat).toHaveAttribute('data-id', '')
    expect(api.getChatMessages).not.toHaveBeenCalled()
    expect(api.getChatHistory).not.toHaveBeenCalledWith(1)
    expect(screen.getByRole('tab', { selected: true })).toHaveTextContent('New chat')
  })

  it('a device with nothing stored lands on the most recent conversation', async () => {
    api.getChatHistory.mockImplementation(async (limit: number) => (limit === 1 ? [row('recent')] : [row('recent'), row('older')]))
    renderPage()
    await waitFor(() => expect(screen.getByTestId('chat')).toHaveAttribute('data-id', 'recent'))
    expect(api.getChatHistory).toHaveBeenCalledWith(1)
  })

  it('a ?chatId= deep link opens that conversation and is dropped from the URL', async () => {
    saveChatSession(KEY, withChatOpened(EMPTY_CHAT_SESSION, 'c1', Date.now()))
    nav.search = 'chatId=deep&mode=plan'
    renderPage()
    await waitFor(() => expect(screen.getByTestId('chat')).toHaveAttribute('data-id', 'deep'))
    expect(nav.replace).toHaveBeenCalledWith('/chat?mode=plan')
    expect(screen.getAllByRole('tab')).toHaveLength(2) // c1 stays open, deep is added
  })

  it('a reply still being produced server-side shows as awaiting', async () => {
    saveChatSession(KEY, withChatOpened(EMPTY_CHAT_SESSION, 'busy', Date.now()))
    api.getChat.mockImplementation(async (id: string) => row(id, { turnInFlight: true }))
    renderPage()
    await waitFor(() => expect(screen.getByTestId('chat')).toHaveAttribute('data-awaiting', 'true'))
  })

  it('a stale pointer (conversation gone) drops its tab instead of hanging', async () => {
    saveChatSession(KEY, withChatOpened(withChatOpened(EMPTY_CHAT_SESSION, 'ok', 1), 'gone', 2))
    api.getChat.mockImplementation(async (id: string) => {
      if (id === 'gone') throw refused(404)
      return row(id)
    })
    renderPage()
    await waitFor(() => expect(screen.getByTestId('chat')).toHaveAttribute('data-id', 'ok'))
    expect(useChatSessionStore.getState().session.openChatIds).toEqual(['ok'])
  })

  it('Classic mobile chat renders a History button that opens the sheet and closes on select or new chat', async () => {
    nav.isMobile = true
    saveChatSession(KEY, withChatOpened(EMPTY_CHAT_SESSION, 'c1', Date.now()))
    renderPage()
    await screen.findByTestId('chat')

    const historyBtn = screen.getByRole('button', { name: 'History' })
    expect(historyBtn).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByTestId('history')).toBeNull()

    fireEvent.click(historyBtn)
    expect(historyBtn).toHaveAttribute('aria-expanded', 'true')
    expect(await screen.findByTestId('history')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Pick chat' }))
    await waitFor(() => expect(screen.queryByTestId('history')).toBeNull())
    expect(screen.getByTestId('chat')).toHaveAttribute('data-id', 'c-pick')

    fireEvent.click(historyBtn)
    expect(await screen.findByTestId('history')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Start new chat' }))
    await waitFor(() => expect(screen.queryByTestId('history')).toBeNull())
  })
})

describe('a new chat that gets its name', () => {
  it('stays the chat on screen: the words being typed are kept and nothing is read again', async () => {
    saveChatSession(KEY, withDraft(EMPTY_CHAT_SESSION, 1))
    renderPage()
    fireEvent.change(await screen.findByLabelText('Message'), { target: { value: 'and one more thing' } })
    const chat = screen.getByTestId('chat')

    fireEvent.click(screen.getByRole('button', { name: 'The reply names the chat' }))

    await waitFor(() => expect(chat).toHaveAttribute('data-id', 'named'))
    expect(screen.getByTestId('chat')).toBe(chat)
    expect(screen.getByLabelText('Message')).toHaveValue('and one more thing')
    expect(session()).toMatchObject({ activeChatId: 'named', draftOpen: false, openChatIds: ['named'] })
    expect(api.getChatMessages).not.toHaveBeenCalled()
  })

  it('gives way to another tab, and is read from the server when the person comes back to it', async () => {
    saveChatSession(KEY, withDraft(withChatOpened(EMPTY_CHAT_SESSION, 'c1', 1), 2))
    renderPage()
    fireEvent.click(await screen.findByRole('button', { name: 'The reply names the chat' }))

    act(() => useChatSessionStore.getState().openChat('c1'))
    await waitFor(() => expect(screen.getByTestId('chat')).toHaveAttribute('data-id', 'c1'))
    act(() => useChatSessionStore.getState().openChat('named'))
    await waitFor(() => expect(screen.getByTestId('chat')).toHaveAttribute('data-id', 'named'))
    expect(api.getChatMessages.mock.calls).toEqual([['c1'], ['named']])
  })

  it('comes back with its messages when the person changes the style', async () => {
    saveChatSession(KEY, withDraft(EMPTY_CHAT_SESSION, 1))
    const { redraw } = renderPage()
    fireEvent.click(await screen.findByRole('button', { name: 'The reply names the chat' }))
    expect(screen.getByTestId('chat')).toHaveAttribute('data-count', '0')

    nav.isStudio = true
    redraw()
    await waitFor(() => expect(screen.getByTestId('chat')).toHaveAttribute('data-count', '1'))
    expect(screen.getByTestId('chat')).toHaveAttribute('data-id', 'named')
  })

  it('does not pull the person back when they chose another chat first', async () => {
    saveChatSession(KEY, withDraft(withChatOpened(EMPTY_CHAT_SESSION, 'c1', 1), 2))
    let answer: (messages: unknown[]) => void = () => {}
    api.getChatMessages.mockImplementation(() => new Promise((resolve) => (answer = resolve)))
    renderPage()
    const name = await screen.findByRole('button', { name: 'The reply names the chat' })

    act(() => useChatSessionStore.getState().openChat('c1'))
    fireEvent.click(name)
    expect(session().activeChatId).toBe('c1')
    await act(async () => answer([]))
    expect(screen.getByTestId('chat')).toHaveAttribute('data-id', 'c1')
  })
})

describe('a chat that cannot be read', () => {
  it.each([
    ['the server failed', () => refused(503)],
    ['there is no network', () => new TypeError('Failed to fetch')],
  ])('%s: every tab stays, and Retry opens the chat', async (_why, failure) => {
    saveChatSession(KEY, withChatOpened(withChatOpened(EMPTY_CHAT_SESSION, 'c1', 1), 'c2', 2))
    api.getChat.mockImplementation(async () => {
      throw failure()
    })
    renderPage()

    const retry = await screen.findByRole('button', { name: 'Retry' })
    expect(session()).toMatchObject({ activeChatId: 'c2', openChatIds: ['c1', 'c2'] })

    api.getChat.mockImplementation(async (id: string) => row(id))
    fireEvent.click(retry)
    await waitFor(() => expect(screen.getByTestId('chat')).toHaveAttribute('data-id', 'c2'))
  })
})

describe('what belongs to one chat', () => {
  const makeMission = (id: string) => act(() => useMissionStore.getState().setActivePlanningMissionId(id))
  const missionShown = () => useMissionStore.getState().activePlanningMissionId
  async function goTo(chatId: string) {
    act(() => useChatSessionStore.getState().openChat(chatId))
    await waitFor(() => expect(screen.getByTestId('chat')).toHaveAttribute('data-id', chatId))
  }

  it('the card of a Mission made in a chat goes with that chat, and comes back with it', async () => {
    saveChatSession(KEY, withChatOpened(withChatOpened(EMPTY_CHAT_SESSION, 'c1', 1), 'c2', 2))
    renderPage()
    await screen.findByTestId('chat')
    makeMission('m-2')

    await goTo('c1')
    expect(missionShown()).toBeNull()
    makeMission('m-1')

    await goTo('c2')
    expect(missionShown()).toBe('m-2')
    await goTo('c1')
    expect(missionShown()).toBe('m-1')
  })

  it('of a Mission made in a new chat stays with it: through a change of style, and once the chat has its name', async () => {
    saveChatSession(KEY, withDraft(withChatOpened(EMPTY_CHAT_SESSION, 'c1', 1), 2))
    const { redraw } = renderPage()
    const before = await screen.findByTestId('chat')
    makeMission('m-1')
    nav.isStudio = true
    redraw()
    await waitFor(() => expect(screen.getByTestId('chat')).not.toBe(before))
    expect(missionShown()).toBe('m-1')

    fireEvent.click(screen.getByRole('button', { name: 'The reply names the chat' }))
    await goTo('c1')
    expect(missionShown()).toBeNull()
    act(() => useChatSessionStore.getState().newDraft())
    await waitFor(() => expect(screen.getByTestId('chat')).toHaveAttribute('data-id', ''))
    expect(missionShown()).toBeNull()
    await goTo('named')
    expect(missionShown()).toBe('m-1')
  })

  it('is forgotten when the person signs out or changes workspace', () => {
    useMissionStore.getState().keepChatMission('', 'm-1')
    resetNonQueryWorkspaceStores()
    expect(useMissionStore.getState().chatMissions).toEqual({})
  })

  it.each([
    ['another chat', 'c2', null],
    ['the same chat', 'c1', 'm-1'],
  ])('after leaving the page, a link to %s shows it only where it was made', async (_which, linked, shown) => {
    saveChatSession(KEY, withChatOpened(EMPTY_CHAT_SESSION, 'c1', 1))
    const { unmount } = renderPage()
    await screen.findByTestId('chat')
    act(() => useMissionStore.getState().setActivePlanningMissionId('m-1'))
    unmount()

    nav.search = `chatId=${linked}`
    renderPage()
    await waitFor(() => expect(screen.getByTestId('chat')).toHaveAttribute('data-id', linked))
    expect(useMissionStore.getState().activePlanningMissionId).toBe(shown)
  })

  it('of a Mission made outside the chat is not drawn in the chat opened next', async () => {
    saveChatSession(KEY, withChatOpened(EMPTY_CHAT_SESSION, 'c1', 1))
    useMissionStore.setState({ activePlanningMissionId: 'm-elsewhere' })
    renderPage()
    await screen.findByTestId('chat')
    expect(useMissionStore.getState().activePlanningMissionId).toBeNull()
  })

  it('goes when a new chat is started from the new chat it was made in', async () => {
    nav.isMobile = true
    saveChatSession(KEY, withDraft(EMPTY_CHAT_SESSION, 1))
    renderPage()
    await screen.findByTestId('chat')
    act(() => useMissionStore.getState().setActivePlanningMissionId('m-1'))
    fireEvent.click(screen.getByRole('button', { name: 'History' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Start new chat' }))
    expect(useMissionStore.getState().activePlanningMissionId).toBeNull()
  })

  it('stays when the new chat it was made in gets its name', async () => {
    saveChatSession(KEY, withDraft(EMPTY_CHAT_SESSION, 1))
    renderPage()
    const name = await screen.findByRole('button', { name: 'The reply names the chat' })
    act(() => useMissionStore.getState().setActivePlanningMissionId('m-1'))
    fireEvent.click(name)
    expect(session().activeChatId).toBe('named')
    expect(useMissionStore.getState().activePlanningMissionId).toBe('m-1')
  })
})

describe('what opening a chat reads', () => {
  it('hands the chat it read to the message box, which asks whether it is the Auto thread', async () => {
    const queryClient = new QueryClient()
    api.getChat.mockImplementation(async (id: string) => row(id, { kind: 'auto' }))
    saveChatSession(KEY, withChatOpened(EMPTY_CHAT_SESSION, 'c1', 1))
    renderPage(queryClient)
    await screen.findByTestId('chat')
    expect(queryClient.getQueryData(autoThreadQueryKey('c1'))).toMatchObject({ id: 'c1', kind: 'auto', userId: 'u-1' })
  })

  it('reads the history once for the other tabs, so one renamed elsewhere has its new name', async () => {
    const opened = withChatOpened(withChatOpened(EMPTY_CHAT_SESSION, 'c1', 1), 'c2', 2)
    saveChatSession(KEY, { ...opened, titles: { c1: 'The launch' } })
    api.getChatHistory.mockResolvedValue([row('c1', { title: 'The launch in May' })])
    renderPage()
    expect(await screen.findByRole('tab', { name: /The launch in May/ })).toBeInTheDocument()
    expect(await screen.findByRole('tab', { name: /Chat c2/ })).toBeInTheDocument()
    act(() => useChatSessionStore.getState().openChat('c1'))
    await waitFor(() => expect(screen.getByTestId('chat')).toHaveAttribute('data-id', 'c1'))
    expect(api.getChatHistory).toHaveBeenCalledTimes(1)
    expect(api.getChat.mock.calls.flat()).toEqual(['c2', 'c1'])
  })

  it('leaves the history alone when the chat on screen is the only tab', async () => {
    saveChatSession(KEY, withChatOpened(EMPTY_CHAT_SESSION, 'c1', 1))
    renderPage()
    expect(await screen.findByRole('tab', { name: /Chat c1/ })).toBeInTheDocument()
    expect(api.getChatHistory).not.toHaveBeenCalled()
  })

  it('names the tabs without a title from the history, and reads one by one only those it lacks', async () => {
    const opened = ['old', 'recent', 'c1'].reduce((all, id, at) => withChatOpened(all, id, at + 1), EMPTY_CHAT_SESSION)
    saveChatSession(KEY, opened)
    api.getChatHistory.mockResolvedValue([row('recent')])
    renderPage()
    expect(await screen.findByRole('tab', { name: /Chat old/ })).toBeInTheDocument()
    expect(screen.getByRole('tab', { name: /Chat recent/ })).toBeInTheDocument()
    expect(api.getChat.mock.calls.flat().sort()).toEqual(['c1', 'old'])
  })
})
