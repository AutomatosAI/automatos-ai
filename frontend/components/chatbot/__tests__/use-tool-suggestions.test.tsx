/**
 * PRD-40/41, PRD-315 5.2 — a tool of the picked agent is chosen in the agent picker's menu, and its suggestions show
 * above the message box: asking again for the same tool puts them away, and one that is chosen is sent.
 */
import { act, renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { request, toastError } = vi.hoisted(() => ({ request: vi.fn(), toastError: vi.fn() }))
vi.mock('sonner', () => ({ toast: { error: toastError } }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))
vi.mock('@/lib/analytics', () => ({ analytics: { track: vi.fn() } }))

import { useToolSuggestions } from '../use-tool-suggestions'

const ANSWER = { suggestions: ['Summarise my unread mail'], has_context: true, source: 'llm' }

function drawn() {
  const onSend = vi.fn()
  const { result } = renderHook(() => useToolSuggestions({ chatId: 'chat-1', userId: 'user-1', onSend }))
  return { result, onSend }
}

beforeEach(() => {
  request.mockReset()
  toastError.mockReset()
})

describe('the suggestions of a tool', () => {
  it('loads them for this chat, and sends the one chosen', async () => {
    request.mockResolvedValue(ANSWER)
    const { result, onSend } = drawn()
    act(() => result.current.ask('GMAIL'))
    await waitFor(() => expect(result.current.bar.suggestions).toEqual(ANSWER.suggestions))
    expect(request).toHaveBeenCalledWith('/api/tools/GMAIL/suggestions?user_id=user-1&session_id=chat-1')
    expect(result.current.bar).toMatchObject({ activeTool: 'GMAIL', hasContext: true, isLoading: false })

    act(() => result.current.bar.onSuggestionClick(ANSWER.suggestions[0]))
    expect(onSend).toHaveBeenCalledWith(ANSWER.suggestions[0])
    expect(result.current.bar.activeTool).toBeNull()
  })

  it('puts them away when the same tool is asked for again', async () => {
    request.mockResolvedValue(ANSWER)
    const { result } = drawn()
    act(() => result.current.ask('GMAIL'))
    await waitFor(() => expect(result.current.bar.isLoading).toBe(false))
    act(() => result.current.ask('GMAIL'))
    expect(result.current.bar.activeTool).toBeNull()
    expect(request).toHaveBeenCalledOnce()
  })

  it('says so when they cannot be loaded, and shows nothing', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    request.mockRejectedValue(new Error('no answer'))
    const { result } = drawn()
    act(() => result.current.ask('GMAIL'))
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('Failed to load suggestions for GMAIL'))
    expect(result.current.bar.activeTool).toBeNull()
  })
})
