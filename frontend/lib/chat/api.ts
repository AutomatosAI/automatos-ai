/**
 * API client for chat operations
 * Uses apiClient for proper Clerk auth + workspace headers.
 */

import type { Chat, ChatMessage, Vote } from '@/types'
import type { ServerChatSession } from '@/lib/chat/chat-session'
import { apiClient } from '@/lib/api-client'

/**
 * Fetch chat history, most recent activity first: the chats after `starting_after` (a chat id), and with
 * `words` only those whose title or messages hold them, however old (PRD-315 5.1).
 */
export async function getChatHistory(
  limit: number = 20,
  starting_after?: string,
  words?: string,
): Promise<Chat[]> {
  const params = new URLSearchParams()
  params.set('limit', limit.toString())
  if (starting_after) {
    params.set('starting_after', starting_after)
  }
  if (words) {
    params.set('q', words)
  }

  return apiClient.request<Chat[]>(`/api/chat/history?${params.toString()}`)
}

/**
 * Get a specific chat by ID
 */
export async function getChat(id: string): Promise<Chat> {
  return apiClient.request<Chat>(`/api/chat/${id}`)
}

/**
 * Delete a chat
 */
export async function deleteChat(id: string): Promise<void> {
  await apiClient.request(`/api/chat/${id}`, { method: 'DELETE' })
}

/**
 * Vote on a message
 */
export async function voteMessage(
  chatId: string,
  messageId: string,
  isUpvoted: boolean
): Promise<void> {
  await apiClient.request('/api/chat/vote', {
    method: 'PATCH',
    body: { chatId, messageId, isUpvoted } as any,
  })
}

/**
 * Get chat messages
 */
export async function getChatMessages(chatId: string): Promise<ChatMessage[]> {
  const rows = await apiClient.request<
    Array<ChatMessage & { source?: { label?: string; origin?: string } | null }>
  >(`/api/chat/${chatId}/messages`)
  // PRD-205 S7: persisted background provenance (messages.source) → the
  // existing metadata badge slot, so "Auto · background" survives reload.
  // PRD-207: VOICE messages render exactly like typed ones (Gerard: "same
  // as old, she just talks it") — provenance stays stored, no badge shown.
  return rows.map((row) =>
    row.source?.label && row.source.origin !== 'voice'
      ? { ...row, metadata: { ...(row.metadata ?? {}), source: row.source.label } }
      : row,
  )
}

/**
 * Gives a chat the title the app made up for it, and answers the title the chat has now. The backend takes it only
 * while the chat still has the title it started with, so it never undoes a rename (PRD-315 5.1): a renamed chat
 * answers its own name. A person's own name for a chat is `renameChat`.
 */
export async function updateChatTitle(id: string, title: string): Promise<string> {
  const saved = await apiClient.patch<{ success: boolean; title?: string }>(`/api/chat/${id}`, { title, automatic: true })
  return saved.title ?? title
}

/** Gives a chat the name a person typed, and answers the title it was saved under. Throws when it was not saved. */
export async function renameChat(id: string, title: string): Promise<string> {
  const saved = await apiClient.patch<{ success: boolean; title?: string }>(`/api/chat/${id}`, { title })
  if (!saved.success) throw new Error(`The backend did not rename chat ${id}`)
  return saved.title ?? title
}

/**
 * PRD-237 S6: the hosted edition's open-conversation tabs (per user, per
 * workspace). The local edition never calls these — its session lives in the
 * browser only (owner decision D1).
 */
export async function getChatSession(): Promise<ServerChatSession> {
  return apiClient.request<ServerChatSession>('/api/chat/session')
}

export async function putChatSession(session: ServerChatSession): Promise<ServerChatSession> {
  return apiClient.request<ServerChatSession>('/api/chat/session', {
    method: 'PUT',
    body: session as any,
  })
}

/**
 * PRD-237 S7: Stop. A turn no longer dies with the connection, so stopping the
 * model is an explicit request that reaches whichever worker holds the turn.
 */
export async function cancelChatTurn(chatId: string): Promise<{ cancelled: boolean }> {
  return apiClient.request<{ cancelled: boolean }>(`/api/chat/${chatId}/cancel`, { method: 'POST' })
}
