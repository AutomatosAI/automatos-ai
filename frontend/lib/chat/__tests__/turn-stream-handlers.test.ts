/**
 * PRD-300 US-209 — the optional parts of a chat turn sent outside React: the page context goes in the body as useChat
 * sends it, and progress lines, narration lines and tool data reach the handlers that ask for them. A turn whose
 * handlers do not ask (the spoken turn) reads exactly as before. Only the network and apiClient are stubbed.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/lib/api-client', () => ({
  apiClient: { getAuthHeaders: async () => ({ Authorization: 'Bearer t0k' }) },
}))

import { chatTurnBody, streamChatTurn, type ChatTurnRequest } from '@/lib/chat/turn-stream'
import type { PageContext } from '@/lib/page-context'

const TYPED: ChatTurnRequest = { chatId: 'c-1', text: 'Orders this week', spokenMode: false }
const LINES = [
  'd:{"type":"progress","data":{"text":"Reading the shop."}}',
  'd:{"type":"narration","data":{"text":"Let me look. "}}',
  'd:{"type":"tool-data","data":{"dashboard_draft":{"title":"Orders"}}}',
  '0:"Here it is."',
]

/** A /api/chat answer whose body is these lines. */
function streamed(lines: readonly string[]) {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(lines.join('\n')))
      controller.close()
    },
  })
  return { ok: true, status: 200, body }
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('chatTurnBody', () => {
  it('carries the page context when the turn gives one, and leaves it out otherwise', () => {
    const context: PageContext = { page: 'dashboards', route: '/dashboards' }
    expect(chatTurnBody({ ...TYPED, context })).toMatchObject({ context })
    expect('context' in chatTurnBody(TYPED)).toBe(false)
  })
})

describe('streamChatTurn', () => {
  it('hands progress, narration and tool data to the handlers that ask for them', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => streamed(LINES)))
    const told = {
      onChatId: vi.fn(),
      onText: vi.fn(),
      onAgent: vi.fn(),
      onProgress: vi.fn(),
      onNarration: vi.fn(),
      onToolData: vi.fn(),
    }
    const outcome = await streamChatTurn(TYPED, told, new AbortController().signal)
    expect(outcome).toEqual({ kind: 'finished' })
    expect(told.onProgress).toHaveBeenCalledWith('Reading the shop.')
    expect(told.onNarration).toHaveBeenCalledWith('Let me look. ')
    expect(told.onToolData).toHaveBeenCalledWith({ dashboard_draft: { title: 'Orders' } })
    expect(told.onText.mock.calls.slice(-1)[0]).toEqual(['Here it is.'])
  })

  it('reads the same stream as before for handlers that do not ask', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => streamed(LINES)))
    const told = { onChatId: vi.fn(), onText: vi.fn(), onAgent: vi.fn() }
    await expect(streamChatTurn(TYPED, told, new AbortController().signal)).resolves.toEqual({ kind: 'finished' })
    expect(told.onText.mock.calls.slice(-1)[0]).toEqual(['Here it is.'])
  })
})
