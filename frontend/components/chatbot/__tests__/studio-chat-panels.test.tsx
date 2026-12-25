/**
 * PRD-315 2.26 and 2.28: the Studio chat's side panels. The Mission panel says what the Mission button
 * does (it opens the Missions page), and in the threads panel Recent follows the open chats at once: the
 * two lists shared the column in equal halves, so one open chat left half a screen of nothing.
 */
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { render, screen, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { cssRules } from '@/lib/__tests__/css-cascade'

const chatApi = vi.hoisted(() => ({ getChat: vi.fn(), getChatMessages: vi.fn(), getChatHistory: vi.fn() }))
vi.mock('@/hooks/use-mobile', () => ({ useIsMobile: () => false, useIsTabletOrBelow: () => false }))
vi.mock('@/hooks/use-auto-now', () => ({ AUTO_NOW_RAIL_MIN_WIDTH: 1280 }))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => ({ data: undefined }) }))
vi.mock('../auto-now-rail', () => ({ AutoNowRail: () => null }))
vi.mock('@/hooks/use-missions-api', () => ({ useMission: () => ({ data: null, isLoading: false }) }))
vi.mock('@/lib/chat/api', () => chatApi)
// Whose chats the list is for (useChatScope).
vi.mock('@/lib/auth-hooks', () => ({ useUser: () => ({ isLoaded: true, isSignedIn: true, user: { id: 'u-1' } }) }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => null }))

import { StudioChatShell } from '../studio-chat-shell'

const FRONTEND = path.resolve(__dirname, '..', '..', '..')
const LIST = ':is(.studio, .sh-chat) .sh-chat-thread-list'

function show(openChatIds: string[] = []) {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <StudioChatShell
        selectedChatId="chat-1"
        selectedChat={null}
        onSelectChat={vi.fn()}
        onNewChat={vi.fn()}
        openChatIds={openChatIds}
        titles={{ 'chat-1': 'Quarterly close' }}
      >
        <div />
      </StudioChatShell>
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  window.localStorage.clear()
  Object.defineProperty(window, 'innerWidth', { configurable: true, value: 1440 })
  chatApi.getChatHistory.mockResolvedValue([])
})

describe('the Mission panel of a chat with none', () => {
  it('says the Mission button opens the Missions page, which is what the button does', () => {
    show()
    expect(screen.getByLabelText('Mission')).toHaveTextContent('To see your Missions, press + in the message box and choose Mission.')
    expect(screen.getByLabelText('Mission')).not.toHaveTextContent(/Mission Mode/i)

    const chat = readFileSync(path.join(FRONTEND, 'components/chatbot/chat.tsx'), 'utf8')
    const presses = Array.from(chat.matchAll(/onMissionClick=\{([^\n]+)\}\n/g), (match) => match[1])
    expect(presses.length).toBeGreaterThan(0)
    for (const press of presses) expect(press).toBe("() => router.push('/assignments?tab=missions')")
  })
})

describe('the threads panel', () => {
  it('puts Recent between the open chats and the recent ones, outside the list that scrolls', () => {
    const { container } = show(['chat-1'])
    const open = screen.getByLabelText('Open chats')
    const recent = screen.getByText('Recent')

    expect(within(open).queryByText('Recent')).toBeNull()
    expect(open.nextElementSibling).toBe(recent)
    expect(recent.nextElementSibling).toBe(container.querySelector('.sh-chat-thread-list:not(.open)'))
  })

  it('has no Recent heading when nothing is open: there is one list then', () => {
    show()
    expect(screen.queryByText('Recent')).toBeNull()
  })

  it('gives the open chats only the room they need, up to half the column, and both lists scroll', () => {
    const rules = cssRules(readFileSync(path.join(FRONTEND, 'app/globals.css'), 'utf8'))
    const body = (selector: string) => rules.filter((rule) => rule.selectors.includes(selector)).map((rule) => rule.body).join(';')

    expect(body(`${LIST}.open`)).toMatch(/flex:\s*0 1 auto/)
    expect(body(`${LIST}.open`)).toMatch(/max-height:\s*50%/)
    expect(body(LIST)).toMatch(/overflow-y:\s*auto/)
    expect(body(LIST)).toMatch(/flex:\s*1;/)
  })
})
