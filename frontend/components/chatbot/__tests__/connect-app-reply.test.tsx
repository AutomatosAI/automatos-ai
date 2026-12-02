/**
 * PRD-286 W4 — Auto's reply draws the inline connect card for each app it asked the person to connect: its live
 * `connectApps` (the `turn_parts` frame) or, reloaded, its saved `connect_app@1` parts. MessageWithReceipts hands them
 * to ThreadCards, which draws the onboarding ConnectAppCard (rendered for real here, over stubbed connection hooks).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen, within } from '@testing-library/react'
import type { ChatMessage } from '@/types'

const hooks = vi.hoisted(() => ({
  connections: [] as Array<{ app_name: string; status: string }>,
  initiate: vi.fn(),
  // PRD-286 W5: `GET /api/tools/connected` as useWorkspaceApps answers it (its needs_connecting says which expired).
  needsConnecting: [] as Array<{ app_name: string; reason?: string }>,
  workspaceApps: vi.fn(),
}))
const ws = vi.hoisted(() => ({ role: 'owner', loading: false }))

vi.mock('../message', () => ({
  Message: ({ message }: { message: ChatMessage }) => <div data-testid="the-message">{message.content}</div>,
}))
vi.mock('@/hooks/use-composio-api', () => ({
  useInitiateConnection: () => ({ mutateAsync: hooks.initiate }),
  useConnectedApps: () => ({ data: hooks.connections, isError: false, refetch: async () => ({ data: hooks.connections }) }),
}))
vi.mock('@/hooks/use-tools-api', () => ({
  useWorkspaceApps: (opts?: { enabled?: boolean }) => {
    hooks.workspaceApps(opts)
    return { data: { apps: [], total: 0, needs_connecting: hooks.needsConnecting } }
  },
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: ws.loading ? null : { role: ws.role }, isLoading: ws.loading }),
}))

import { ASK_TO_CONNECT } from '@/components/tools/copy'
import { MessageWithReceipts } from '../message-with-receipts'

const GMAIL_PART = { type: 'connect_app@1', app_name: 'GMAIL', display_name: 'Gmail' }
const TEXT = { type: 'text', text: 'I need Gmail to send that. Connect it and I will carry on.' }

function reply(parts: readonly unknown[] = [TEXT], extra: Record<string, unknown> = {}): ChatMessage {
  return { id: 'a1', role: 'assistant', content: TEXT.text, parts, ...extra } as unknown as ChatMessage
}

function renderReply(message: ChatMessage, isReadonly = false) {
  return render(
    <MessageWithReceipts chatId="c1" message={message} isReadonly={isReadonly}
      setMessages={vi.fn() as never} regenerate={vi.fn()} />,
  )
}

beforeEach(() => {
  hooks.connections = []
  hooks.needsConnecting = []
  hooks.workspaceApps.mockReset()
  ws.role = 'owner'
  ws.loading = false
})
afterEach(() => {
  cleanup()
})

describe('a reply that asked for an app', () => {
  it('draws the connect card from its saved part, with the app’s display name, under the reply', () => {
    renderReply(reply([TEXT, GMAIL_PART]))

    const card = screen.getByTestId('connect-app-card')
    expect(card).toHaveAttribute('data-app', 'GMAIL')
    expect(card).toHaveAttribute('data-state', 'idle')
    expect(within(card).getByTestId('connect-app-button')).toHaveTextContent('Connect Gmail')
    expect(screen.getByTestId('the-message').compareDocumentPosition(card) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('draws it from the live frame too, before anything is saved', () => {
    renderReply(reply([TEXT], { connectApps: [{ appName: 'GMAIL', displayName: 'Gmail' }] }))

    expect(screen.getByTestId('connect-app-card')).toHaveTextContent('Connect Gmail')
  })

  it('draws one card per app, each once', () => {
    const slack = { type: 'connect_app@1', app_name: 'SLACK', display_name: 'Slack' }
    renderReply(reply([TEXT, GMAIL_PART, slack, GMAIL_PART]))

    expect(screen.getAllByTestId('connect-app-card').map((card) => card.getAttribute('data-app'))).toEqual(['GMAIL', 'SLACK'])
  })

  it('shows an app connected since (say, before a reload) as connected, with no Connect', () => {
    hooks.connections = [{ app_name: 'GMAIL', status: 'active' }]
    renderReply(reply([TEXT, GMAIL_PART]))

    expect(screen.getByTestId('connect-app-card')).toHaveAttribute('data-state', 'connected')
    expect(screen.queryByTestId('connect-app-button')).toBeNull()
  })

  it('an editor reads who can connect, and gets no button', () => {
    ws.role = 'editor'
    renderReply(reply([TEXT, GMAIL_PART]))

    expect(screen.queryByTestId('connect-app-button')).toBeNull()
    expect(screen.getByTestId('ask-to-connect')).toHaveTextContent(ASK_TO_CONNECT)
  })
})

describe('an app whose sign-in expired (PRD-286 W5)', () => {
  it('draws the Reconnect wording from the shared workspace apps read; the other apps keep Connect', () => {
    hooks.needsConnecting = [{ app_name: 'GMAIL', reason: 'expired' }, { app_name: 'SLACK', reason: 'agents' }]
    const slack = { type: 'connect_app@1', app_name: 'SLACK', display_name: 'Slack' }
    renderReply(reply([TEXT, GMAIL_PART, slack]))

    const [gmail, other] = screen.getAllByTestId('connect-app-card')
    expect(within(gmail).getByTestId('connect-app-button')).toHaveTextContent('Reconnect Gmail')
    expect(gmail).toHaveTextContent('The sign-in to Gmail has expired.')
    expect(within(other).getByTestId('connect-app-button')).toHaveTextContent('Connect Slack')
    expect(within(other).getByTestId('connect-app-button')).not.toHaveTextContent(/Reconnect/)
    expect(other).toHaveTextContent('Auto needs Slack for this.')
    expect(new Set(hooks.workspaceApps.mock.calls.map(([opts]) => JSON.stringify(opts)))).toEqual(new Set(['{"enabled":true}']))
  })

  it('an app with no reason, or one agents need, reads Connect as before', () => {
    hooks.needsConnecting = [{ app_name: 'GMAIL' }]
    renderReply(reply([TEXT, GMAIL_PART]))

    const button = screen.getByTestId('connect-app-button')
    expect(button).toHaveTextContent('Connect Gmail')
    expect(button).not.toHaveTextContent(/Reconnect/)
  })
})

describe('no card', () => {
  it('for a reply that asked for none', () => {
    renderReply(reply())
    expect(screen.queryByTestId('connect-app-card')).toBeNull()
    expect(screen.queryByTestId('thread-connect-apps')).toBeNull()
  })

  it('for a malformed part', () => {
    renderReply(reply([TEXT, { type: 'connect_app@1', app_name: '../x', display_name: 'X' }]))
    expect(screen.queryByTestId('connect-app-card')).toBeNull()
  })

  it('on a user message, or on a read-only chat', () => {
    renderReply({ id: 'u1', role: 'user', content: 'hi', parts: [GMAIL_PART] } as unknown as ChatMessage)
    renderReply(reply([TEXT, GMAIL_PART]), true)
    expect(screen.queryByTestId('connect-app-card')).toBeNull()
  })
})
