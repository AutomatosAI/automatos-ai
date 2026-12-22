/** A small stand-in for the chat routes, for the tests of the two chat lists (Studio's and Classic's). */
import { fireEvent, screen, within } from '@testing-library/react'
import { vi } from 'vitest'
import type { Chat } from '@/types'

export function chatRow(id: string, title: string, over: Partial<Chat> = {}): Chat {
  return { id, title, userId: 'u-1', createdAt: '2026-12-01T09:00:00Z', updatedAt: '2026-12-01T09:00:00Z', visibility: 'private', ...over }
}

/** `count` chats, newest first: "Chat 1", "Chat 2" and on. */
export function chatRows(count: number): Chat[] {
  return Array.from({ length: count }, (_, index) => chatRow(`chat-${index + 1}`, `Chat ${index + 1}`))
}

/** Answers as the routes do: a page after a cursor, words found in any chat's title, a rename and a delete that last. */
export function chatsBackend(rows: readonly Chat[]) {
  let held = [...rows]
  return {
    getChatHistory: vi.fn(async (limit = 20, after?: string, words?: string): Promise<Chat[]> => {
      const found = words ? held.filter((chat) => chat.title.toLowerCase().includes(words.toLowerCase())) : held
      const from = after ? found.findIndex((chat) => chat.id === after) + 1 : 0
      return found.slice(from, from + limit)
    }),
    getChat: vi.fn(async (id: string) => held.find((chat) => chat.id === id) ?? chatRow(id, 'Not in the list')),
    getChatMessages: vi.fn(async () => []),
    renameChat: vi.fn(async (id: string, title: string) => {
      held = held.map((chat) => (chat.id === id ? { ...chat, title } : chat))
      return title
    }),
    deleteChat: vi.fn(async (id: string) => {
      held = held.filter((chat) => chat.id !== id)
    }),
    addAtTop: (chat: Chat) => {
      held = [chat, ...held]
    },
  }
}

/** Opens a chat's menu from the keyboard and chooses `item`. */
export async function chooseInMenu(menuButton: HTMLElement, item: string): Promise<void> {
  fireEvent.keyDown(menuButton, { key: 'Enter' })
  fireEvent.click(within(await screen.findByRole('menu')).getByRole('menuitem', { name: item }))
}

/** jsdom has none, and the menu measures itself with it. */
export function stubResizeObserver(): void {
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
}
