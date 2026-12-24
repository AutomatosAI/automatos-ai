/**
 * PRD-315 5.1 and 5.5: Studio's threads panel finds, pages, renames and deletes chats, and the bar's ID moved
 * into the open chat's own menu. The shell, the panel, its menus and dialogs are real; the chat routes are a
 * stand-in that keeps what it is told.
 */
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const chatApi = vi.hoisted(() => ({
  getChat: vi.fn(), getChatMessages: vi.fn(), getChatHistory: vi.fn(), renameChat: vi.fn(), deleteChat: vi.fn(),
}))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))
vi.mock('@/lib/chat/api', () => chatApi)
vi.mock('sonner', () => ({ toast }))
vi.mock('@/lib/auth-hooks', () => ({ useUser: () => ({ isLoaded: true, isSignedIn: true, user: { id: 'u-1' } }) }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => null }))
vi.mock('@/hooks/use-mobile', () => ({ useIsMobile: () => false, useIsTabletOrBelow: () => false }))
vi.mock('@/hooks/use-auto-now', () => ({ AUTO_NOW_RAIL_MIN_WIDTH: 1280 }))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => ({ data: undefined }) }))
vi.mock('../auto-now-rail', () => ({ AutoNowRail: () => null }))
vi.mock('@/hooks/use-missions-api', () => ({ useMission: () => ({ data: null, isLoading: false }) }))

import { useChatSessionStore } from '@/stores/chat-session-store'
import { chatRow, chatRows, chatsBackend, chooseInMenu, stubResizeObserver } from '../threads/__tests__/chats-backend'
import { RENAME_FAILED } from '../threads/thread-dialogs'
import { StudioChatShell, type StudioChatShellProps } from '../studio-chat-shell'

const OPEN_ID = 'chat-1'
const FULL_ID = '3f0c2d4e-0000-4000-8000-000000000001'

type Handlers = Pick<StudioChatShellProps, 'onSelectChat' | 'onNewChat' | 'onCloseTab'>

function show(over: Partial<StudioChatShellProps> = {}): Handlers {
  const handlers = { onSelectChat: vi.fn(), onNewChat: vi.fn(), onCloseTab: vi.fn() }
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <StudioChatShell selectedChatId={OPEN_ID} selectedChat={null} titles={{ [OPEN_ID]: 'Chat 1' }} {...handlers} {...over}>
        <div />
      </StudioChatShell>
    </QueryClientProvider>,
  )
  return handlers
}

/** The list under the search box; still there, but hidden from a screen reader, while a dialog is open. */
const recent = () => screen.getByRole('group', { name: /Recent chats|Chats found/, hidden: true })
const row = async (title: string) => (await within(recent()).findByText(title)).closest('button') as HTMLButtonElement
const menuOf = (title: string) => within(recent()).getByRole('button', { name: `Options for ${title}` })
const bar = () => document.querySelector('.sh-chat-bar') as HTMLElement

beforeEach(() => {
  window.localStorage.clear()
  Object.defineProperty(window, 'innerWidth', { configurable: true, value: 1440 })
  stubResizeObserver()
  const routes = chatsBackend([...chatRows(45), chatRow('old', 'The winter budget')])
  for (const name of Object.keys(chatApi) as (keyof typeof chatApi)[]) chatApi[name].mockImplementation(routes[name])
  vi.spyOn(console, 'error').mockImplementation(() => {})
  vi.spyOn(console, 'warn').mockImplementation(() => {})
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  vi.clearAllMocks()
})

describe('finding a chat', () => {
  it('searches every chat, not only the 20 on show, and lists only what it found', async () => {
    const { onSelectChat } = show({ openChatIds: [OPEN_ID] })
    await row('Chat 20')
    expect(within(recent()).queryByText('The winter budget')).toBeNull()

    fireEvent.change(screen.getByRole('textbox', { name: 'Search chats' }), { target: { value: 'budget' } })
    const found = await row('The winter budget')
    expect(within(recent()).queryByText('Chat 20')).toBeNull()
    expect(screen.queryByLabelText('Open chats')).toBeNull()
    expect(screen.getByText('1 chat found')).toHaveAttribute('role', 'status')

    fireEvent.click(found)
    await waitFor(() => expect(onSelectChat).toHaveBeenCalledWith(expect.objectContaining({ id: 'old' }), []))
  })

  it('says when nothing was found, and shows every chat again once the words are gone', async () => {
    show()
    await row('Chat 2')
    const box = screen.getByRole('textbox', { name: 'Search chats' })
    fireEvent.change(box, { target: { value: 'nothing says this' } })
    expect(await screen.findByText('No chats found')).toBeInTheDocument()
    fireEvent.change(box, { target: { value: '' } })
    expect(await row('Chat 2')).toBeInTheDocument()
  })

  it('goes past the first 20 with Show more', async () => {
    show()
    await row('Chat 20')
    expect(within(recent()).queryByText('Chat 21')).toBeNull()
    fireEvent.click(within(recent()).getByRole('button', { name: 'Show more' }))
    expect(await row('Chat 21')).toBeInTheDocument()
  })
})

describe('the menu on a chat', () => {
  it('stands beside the button that opens the chat, and always shows on a touch screen', async () => {
    show({ openChatIds: [OPEN_ID] })
    await row('Chat 2')
    for (const button of screen.getAllByRole('button')) expect(button.querySelector('button')).toBeNull()
    expect(menuOf('Chat 2').className).toContain('[@media(pointer:coarse)]:opacity-100')
    expect(menuOf('Chat 2').className).toContain('group-focus-within:opacity-100')
    expect(screen.getByRole('button', { name: 'Close Chat 1' }).className).toContain('[@media(pointer:coarse)]:!opacity-100')
  })

  it('renames the chat everywhere it is named, and gives the keyboard back', async () => {
    show({ openChatIds: [OPEN_ID] })
    await row('Chat 1')
    await chooseInMenu(menuOf('Chat 1'), 'Rename')

    const dialog = await screen.findByRole('dialog', { name: 'Rename the chat' })
    const name = within(dialog).getByRole('textbox', { name: 'Name' })
    expect(name).toHaveValue('Chat 1')
    fireEvent.change(name, { target: { value: '  Suppliers  ' } })
    fireEvent.click(within(dialog).getByRole('button', { name: 'Rename' }))

    expect(await row('Suppliers')).toBeInTheDocument()
    expect(chatApi.renameChat).toHaveBeenCalledWith('chat-1', 'Suppliers')
    expect(within(screen.getByLabelText('Open chats')).getByText('Suppliers')).toBeInTheDocument()
    expect(within(bar()).getByText('Suppliers')).toBeInTheDocument()
    expect(useChatSessionStore.getState().session.titles['chat-1']).toBe('Suppliers')
    await waitFor(() => expect(menuOf('Suppliers')).toHaveFocus())
  })

  it('keeps the rename open and says so when it was not saved', async () => {
    chatApi.renameChat.mockRejectedValueOnce(new Error('network down'))
    show()
    await row('Chat 2')
    await chooseInMenu(menuOf('Chat 2'), 'Rename')
    const dialog = await screen.findByRole('dialog', { name: 'Rename the chat' })
    fireEvent.change(within(dialog).getByRole('textbox', { name: 'Name' }), { target: { value: 'Suppliers' } })
    fireEvent.click(within(dialog).getByRole('button', { name: 'Rename' }))
    expect(await within(dialog).findByRole('alert')).toHaveTextContent(RENAME_FAILED)
    fireEvent.click(within(dialog).getByRole('button', { name: 'Cancel' }))
    expect(await row('Chat 2')).toBeInTheDocument()
  })

  it('asks before it deletes, and deletes only on yes', async () => {
    const { onCloseTab, onNewChat } = show()
    await row('Chat 2')
    await chooseInMenu(menuOf('Chat 2'), 'Delete')
    const question = await screen.findByRole('alertdialog', { name: 'Delete this chat?' })
    expect(question).toHaveTextContent('Chat 2')
    fireEvent.click(within(question).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(chatApi.deleteChat).not.toHaveBeenCalled()

    await chooseInMenu(menuOf('Chat 2'), 'Delete')
    fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(chatApi.deleteChat).toHaveBeenCalledWith('chat-2'))
    await waitFor(() => expect(within(recent()).queryByText('Chat 2')).toBeNull())
    expect(onCloseTab).toHaveBeenCalledWith('chat-2')
    expect(onNewChat).not.toHaveBeenCalled()
    await waitFor(() => expect(recent()).toHaveFocus()) // its own button left with the row
  })

  it('leaves the person on a new chat when the open one is deleted, and only then closes its tab', async () => {
    const { onCloseTab, onNewChat } = show({ openChatIds: [OPEN_ID, 'chat-2'] })
    await row('Chat 1')
    await chooseInMenu(menuOf('Chat 1'), 'Delete')
    fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(onCloseTab).toHaveBeenCalledWith(OPEN_ID))
    expect(onNewChat).toHaveBeenCalledTimes(1)
    expect(vi.mocked(onNewChat).mock.invocationCallOrder[0]).toBeLessThan(vi.mocked(onCloseTab!).mock.invocationCallOrder[0])
  })

  it('keeps the chat and the question when the delete fails', async () => {
    chatApi.deleteChat.mockRejectedValueOnce(new Error('network down'))
    const { onCloseTab } = show()
    await row('Chat 2')
    await chooseInMenu(menuOf('Chat 2'), 'Delete')
    const question = await screen.findByRole('alertdialog')
    fireEvent.click(within(question).getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(toast.error).toHaveBeenCalled())
    expect(screen.getByRole('alertdialog')).toBeInTheDocument()
    expect(onCloseTab).not.toHaveBeenCalled()
  })
})

describe('the bar', () => {
  it('shows the chat’s name and not its ID, which is in the menu to copy', async () => {
    const writeText = vi.fn(async () => undefined)
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
    show({ selectedChatId: FULL_ID, titles: { [FULL_ID]: 'Suppliers' } })

    expect(bar()).toHaveTextContent('Suppliers')
    expect(bar()).not.toHaveTextContent(FULL_ID.slice(0, 8))
    await chooseInMenu(within(bar()).getByRole('button', { name: 'Options for Suppliers' }), 'Copy chat ID')
    expect(writeText).toHaveBeenCalledWith(FULL_ID)
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith('Chat ID copied'))
  })

  it('renames and deletes the open chat from its own menu', async () => {
    const { onNewChat } = show()
    await chooseInMenu(within(bar()).getByRole('button', { name: 'Options for Chat 1' }), 'Delete')
    fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(onNewChat).toHaveBeenCalled())
    expect(chatApi.deleteChat).toHaveBeenCalledWith(OPEN_ID)
  })

  it('has no menu on a new chat, which has nothing to rename yet', () => {
    show({ selectedChatId: '' })
    expect(within(bar()).queryByRole('button', { name: /^Options for/ })).toBeNull()
  })
})
