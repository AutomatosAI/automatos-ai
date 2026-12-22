/**
 * PRD-300 (owner's decision of 13 Dec 2026) — Auto's reply draws the dashboard tile it drew, under the reply: from its
 * live `dashboardCard` (the `turn_parts` frame) or, reloaded, from its saved `dashboard_card@1` part. MessageWithReceipts
 * hands it to ThreadCards with the chat and the reply's own time, which says when a connected app's card reads. None on
 * a read-only chat, and none on a person's message. The surface is a stand-in that draws the figure it was handed.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ChatMessage } from '@/types'

const api = vi.hoisted(() => ({ draftDashboard: vi.fn(), listDashboards: vi.fn(), getDashboard: vi.fn() }))
const chatMocks = vi.hoisted(() => ({ setMessages: vi.fn(), regenerate: vi.fn() }))
const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'owner' as string, dashboards: true },
  isLoading: false,
}))

vi.mock('../message', () => ({
  Message: ({ message }: { message: ChatMessage }) => <div data-testid="the-message">{message.id}</div>,
}))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock('@/components/dashboards/tiles/dashboard-surface', async () => {
  const { StandInSurface } = await import('@/components/dashboards/chat-card/__tests__/card-test-support')
  return { DashboardSurface: StandInSurface }
})

import {
  FakeObserver, forgetObservers, newClient, scrollIntoView, wrapperOf,
} from '@/components/dashboards/chat-card/__tests__/card-test-support'
import { APP_PART, BOARD_CARD, BOARD_PART, CARD_FIGURE, cardAnswer } from '@/lib/dashboards/__tests__/card-fixtures'
import { MessageWithReceipts } from '../message-with-receipts'

const TEXT = { type: 'text', text: 'Here are your tasks by status.' }
const TWO_DAYS = 2 * 24 * 60 * 60_000

function reply(parts: readonly unknown[], extra: Record<string, unknown> = {}): ChatMessage {
  return { id: 'a1', role: 'assistant', content: TEXT.text, parts, ...extra } as unknown as ChatMessage
}

function renderReply(message: ChatMessage, isReadonly = false) {
  return render(
    <MessageWithReceipts chatId="c1" message={message} isReadonly={isReadonly}
      setMessages={chatMocks.setMessages as never} regenerate={chatMocks.regenerate} />,
    { wrapper: wrapperOf(newClient()) },
  )
}

beforeEach(() => {
  vi.stubGlobal('IntersectionObserver', FakeObserver)
  Object.values(api).forEach((fn) => fn.mockReset())
  api.draftDashboard.mockResolvedValue(cardAnswer(BOARD_CARD))
  api.listDashboards.mockResolvedValue([])
})
afterEach(() => {
  cleanup()
  forgetObservers()
  vi.unstubAllGlobals()
})

describe('a reply that drew a dashboard tile', () => {
  it('draws the card under the reply from its saved part, with its figures once in view', async () => {
    renderReply(reply([TEXT, BOARD_PART]))
    const card = screen.getByTestId('thread-dashboard-card')
    expect(card).toHaveTextContent(BOARD_CARD.title)
    expect(screen.getByTestId('the-message').compareDocumentPosition(card) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()

    scrollIntoView()

    expect(await screen.findByTestId('card-figure')).toHaveTextContent(String(CARD_FIGURE))
    expect(api.draftDashboard).toHaveBeenCalledWith(BOARD_CARD.document)
  })

  it('draws it from the live frame too, before anything is saved', () => {
    renderReply(reply([TEXT], { dashboardCard: BOARD_CARD }))
    expect(screen.getByTestId('dashboard-tile-card')).toHaveTextContent(BOARD_CARD.title)
  })

  it("passes the reply's time: a connected app's card two days old waits for a press", () => {
    renderReply(reply([TEXT, APP_PART], { createdAt: new Date(Date.now() - TWO_DAYS).toISOString() }))
    scrollIntoView()
    expect(screen.getByTestId('dashboard-tile-card')).toHaveAttribute('data-reads', 'on_press')
    expect(api.draftDashboard).not.toHaveBeenCalled()
  })
})

describe('no card', () => {
  it('on a read-only chat, on a person’s message, or for a part that breaks the contract', () => {
    renderReply(reply([TEXT, BOARD_PART]), true)
    renderReply({ id: 'u1', role: 'user', content: 'hi', parts: [BOARD_PART] } as unknown as ChatMessage)
    renderReply(reply([TEXT, { ...BOARD_PART, title: '' }]))
    expect(screen.queryByTestId('thread-dashboard-card')).toBeNull()
    expect(api.draftDashboard).not.toHaveBeenCalled()
  })
})
