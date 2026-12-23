/**
 * PRD-315 5.1: what the list of chats asks the backend: a search goes to it, so an old chat is found; a title the
 * app made up says so, and never undoes a rename; a rename answers the title that was saved, or fails.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'

const apiClient = vi.hoisted(() => ({ request: vi.fn(), patch: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient }))

import { getChatHistory, renameChat, updateChatTitle } from '@/lib/chat/api'

beforeEach(() => {
  apiClient.request.mockReset().mockResolvedValue([])
  apiClient.patch.mockReset()
})

describe('the list of chats', () => {
  it('sends the words searched for, as typed', async () => {
    await getChatHistory(21, undefined, 'tax & budget')
    expect(apiClient.request).toHaveBeenCalledWith('/api/chat/history?limit=21&q=tax+%26+budget')
  })

  it('asks for the page after a chat, and for every chat when there are no words', async () => {
    await getChatHistory(21, 'chat-20')
    expect(apiClient.request).toHaveBeenCalledWith('/api/chat/history?limit=21&starting_after=chat-20')
  })
})

describe('the title of a chat', () => {
  it('says when the app made it up, so the backend keeps the name a person gave', async () => {
    apiClient.patch.mockResolvedValue({ success: true, title: 'Suppliers' })
    await expect(updateChatTitle('chat-1', 'First words of the chat')).resolves.toBe('Suppliers')
    expect(apiClient.patch).toHaveBeenCalledWith('/api/chat/chat-1', { title: 'First words of the chat', automatic: true })
  })

  it('is saved as the person typed it, and answers what was saved', async () => {
    apiClient.patch.mockResolvedValue({ success: true, title: 'Suppliers' })
    await expect(renameChat('chat-1', ' Suppliers ')).resolves.toBe('Suppliers')
    expect(apiClient.patch).toHaveBeenCalledWith('/api/chat/chat-1', { title: ' Suppliers ' })
  })

  it('fails when the backend did not save it', async () => {
    apiClient.patch.mockResolvedValue({ success: false })
    await expect(renameChat('chat-1', 'Suppliers')).rejects.toThrow('did not rename')
  })
})
