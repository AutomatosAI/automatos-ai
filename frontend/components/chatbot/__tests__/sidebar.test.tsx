/**
 * PRD-315 5.1: Classic's chat history has what Studio's threads panel has: a search over every chat, Show more past
 * the first 20, and a menu on each chat with Rename and Delete. A failed read used to say there was no history.
 * The list, its menus and dialogs are real; the chat routes are a stand-in that keeps what it is told.
 */
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const chatApi = vi.hoisted(() => ({
  getChat: vi.fn(), getChatMessages: vi.fn(), getChatHistory: vi.fn(), renameChat: vi.fn(), deleteChat: vi.fn(),
}))
vi.mock('@/lib/chat/api', () => chatApi)
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/lib/auth-hooks', () => ({ useUser: () => ({ isLoaded: true, isSignedIn: true, user: { id: 'u-1' } }) }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => null }))

import { AppSidebar } from '../sidebar'
import { chatRow, chatRows, chatsBackend, chooseInMenu, stubResizeObserver } from '../threads/__tests__/chats-backend'

function show(activeChatId: string | null = null) {
  const handlers = { onChatSelect: vi.fn(), onNewChat: vi.fn(), onChatClosed: vi.fn() }
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <AppSidebar activeChatId={activeChatId} {...handlers} />
    </QueryClientProvider>,
  )
  return handlers
}

const row = async (title: string) => (await screen.findByText(title)).closest('button') as HTMLButtonElement
const menuOf = (title: string) => screen.getByRole('button', { name: `Options for ${title}` })
const search = (words: string) => fireEvent.change(screen.getByRole('textbox', { name: 'Search chats' }), { target: { value: words } })

beforeEach(() => {
  window.localStorage.clear()
  stubResizeObserver()
  const routes = chatsBackend([...chatRows(45), chatRow('old', 'The winter budget')])
  for (const name of Object.keys(chatApi) as (keyof typeof chatApi)[]) chatApi[name].mockImplementation(routes[name])
  vi.spyOn(console, 'error').mockImplementation(() => {})
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  vi.clearAllMocks()
})

describe('finding a chat in Classic', () => {
  it('searches every chat, not only the 20 on show', async () => {
    const { onChatSelect } = show()
    await row('Chat 20')
    expect(screen.queryByText('The winter budget')).toBeNull()

    search('budget')
    const found = await row('The winter budget')
    expect(screen.queryByText('Chat 20')).toBeNull()
    expect(screen.getByText('1 chat found')).toHaveAttribute('role', 'status')
    fireEvent.click(found)
    await waitFor(() => expect(onChatSelect).toHaveBeenCalledWith(expect.objectContaining({ id: 'old' }), []))
  })

  it('goes past the first 20 with Show more', async () => {
    show()
    await row('Chat 20')
    expect(screen.queryByText('Chat 21')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    expect(await row('Chat 21')).toBeInTheDocument()
  })

  it('says the chats could not be read, not that there are none, and reads them again on Retry', async () => {
    chatApi.getChatHistory.mockRejectedValueOnce(new Error('network down'))
    show()
    expect(await screen.findByRole('alert')).toHaveTextContent("Couldn't load your chats")
    expect(screen.queryByText('No chat history')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await row('Chat 2')).toBeInTheDocument()
  })
})

describe('the menu on a chat in Classic', () => {
  it('stands beside the button that opens the chat, and always shows on a touch screen', async () => {
    show()
    await row('Chat 2')
    for (const button of screen.getAllByRole('button')) expect(button.querySelector('button')).toBeNull()
    expect(menuOf('Chat 2').className).toContain('[@media(pointer:coarse)]:opacity-100')
  })

  it('renames the chat', async () => {
    show()
    await row('Chat 2')
    await chooseInMenu(menuOf('Chat 2'), 'Rename')
    const dialog = await screen.findByRole('dialog', { name: 'Rename the chat' })
    fireEvent.change(within(dialog).getByRole('textbox', { name: 'Name' }), { target: { value: 'Suppliers' } })
    fireEvent.click(within(dialog).getByRole('button', { name: 'Rename' }))
    expect(await row('Suppliers')).toBeInTheDocument()
    expect(chatApi.renameChat).toHaveBeenCalledWith('chat-2', 'Suppliers')
  })

  it('asks before it deletes, in the page and not in a browser box', async () => {
    const browserBox = vi.spyOn(window, 'confirm').mockReturnValue(true)
    const { onChatClosed, onNewChat } = show('chat-1')
    await row('Chat 2')
    await chooseInMenu(menuOf('Chat 2'), 'Delete')
    const question = await screen.findByRole('alertdialog', { name: 'Delete this chat?' })
    expect(browserBox).not.toHaveBeenCalled()
    expect(chatApi.deleteChat).not.toHaveBeenCalled()

    fireEvent.click(within(question).getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(onChatClosed).toHaveBeenCalledWith('chat-2'))
    expect(chatApi.deleteChat).toHaveBeenCalledWith('chat-2')
    expect(onNewChat).not.toHaveBeenCalled()
    await waitFor(() => expect(screen.queryByText('Chat 2')).toBeNull())
  })

  it('leaves the person on a new chat when the open one is deleted, and only then closes its tab', async () => {
    const { onChatClosed, onNewChat } = show('chat-1')
    await row('Chat 1')
    await chooseInMenu(menuOf('Chat 1'), 'Delete')
    fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(onChatClosed).toHaveBeenCalledWith('chat-1'))
    expect(onNewChat).toHaveBeenCalledTimes(1)
    expect(onNewChat.mock.invocationCallOrder[0]).toBeLessThan(onChatClosed.mock.invocationCallOrder[0])
  })
})
