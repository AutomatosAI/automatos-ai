import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import type { ChatMessage } from '@/types'

const studioChatState = {
  messages: [] as ChatMessage[],
  status: 'ready' as 'ready' | 'streaming' | 'error',
  setMessages: vi.fn(),
  sendMessage: vi.fn(),
  stop: vi.fn(),
  reload: vi.fn(),
  errorCode: null as string | null,
}

const widgetChatState = {
  messages: [] as ChatMessage[],
  isLoading: false,
  sendMessage: vi.fn(),
  stop: vi.fn(),
}

const workspaceStoreState = {
  widgetIds: [] as string[],
  widgets: {} as Record<string, unknown>,
  activeWidgetId: null as string | null,
  addWidget: vi.fn(),
  clearWidgets: vi.fn(),
  setActiveWidget: vi.fn(),
  dispatchMemoryInjected: vi.fn(),
  dispatchMemoryStored: vi.fn(),
  dispatchWorkflowUpdate: vi.fn(),
}

vi.mock('@/lib/chat/use-studio-chat', () => ({
  useStudioChat: () => studioChatState,
}))

vi.mock('@/lib/chat/hooks', () => ({
  useChat: () => widgetChatState,
}))

vi.mock('@/lib/page-context', () => ({
  usePageContext: () => ({ page: 'chat', route: '/chat' }),
}))

vi.mock('@/lib/generated/page-manifest', () => ({
  getPageEntry: () => ({ quick_prompts: [] }),
}))

vi.mock('@/contexts/role-context', () => ({
  useSystemRole: () => ({ isAdmin: false }),
}))

vi.mock('@/hooks/use-chat-session', () => ({
  useChatSessionHydration: () => ({ hydrated: true }),
}))

vi.mock('@/stores/chat-session-store', () => ({
  useChatSessionStore: (selector: (s: Record<string, unknown>) => unknown) =>
    selector({
      session: { activeChatId: null, openChatIds: [], unreadChatIds: [], titles: {} },
      openChat: vi.fn(),
      newDraft: vi.fn(),
      closeTab: vi.fn(),
      chatIdAssigned: vi.fn(),
      setTitles: vi.fn(),
    }),
}))

vi.mock('@/lib/chat/api', () => ({
  updateChatTitle: vi.fn(),
  getChat: vi.fn().mockResolvedValue(null),
  getChatHistory: vi.fn().mockResolvedValue([]),
  getChatMessages: vi.fn().mockResolvedValue([]),
}))

vi.mock('@/lib/api-client', () => ({
  apiClient: { request: vi.fn() },
}))

vi.mock('@/lib/auth-hooks', () => ({
  useUser: () => ({ user: { firstName: 'Alex' } }),
}))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
}))

vi.mock('@/stores/workspace-store', () => {
  const hook = (selector: (s: typeof workspaceStoreState) => unknown) =>
    selector(workspaceStoreState)
  hook.getState = () => workspaceStoreState
  return { useWorkspaceStore: hook }
})

vi.mock('@/components/workspace', () => ({
  Canvas: () => <div data-testid="mock-canvas" />,
}))

vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 1, onboarding: { stage: 'completed' } } }),
}))

vi.mock('@/components/onboarding/onboarding-opener', () => ({ OnboardingOpener: () => null }))
// Which card shows is first-run-card.test.tsx's; here it is one card a person can close.
vi.mock('@/components/onboarding/first-run-card', async () => {
  const { useState } = await import('react')
  function FirstRunCard() {
    const [closed, setClosed] = useState(false)
    return closed ? null : <button type="button" onClick={() => setClosed(true)}>Close the card</button>
  }
  return { FirstRunCard }
})

vi.mock('@/components/ui/resizable', () => ({
  ResizablePanelGroup: ({ children }: { children: ReactNode }) => <div>{children}</div>,
  ResizablePanel: ({ children }: { children: ReactNode }) => <div>{children}</div>,
  ResizableHandle: () => <div />,
}))

vi.mock('@/components/suggestions/ToolSuggestionBar', () => ({ ToolSuggestionBar: () => null }))
vi.mock('@/lib/analytics', () => ({ analytics: { track: vi.fn() } }))

vi.mock('@/stores/mission-store', () => ({
  useMissionStore: (selector: (s: Record<string, unknown>) => unknown) =>
    selector({
      isMissionMode: false,
      setMissionMode: vi.fn(),
      isPlanMode: false,
      setPlanMode: vi.fn(),
      setActivePlanningMissionId: vi.fn(),
      activePlanningMissionId: null,
    }),
}))

vi.mock('@/hooks/use-missions-api', () => ({
  useCreateMission: () => ({ mutateAsync: vi.fn() }),
}))

vi.mock('@/hooks/use-agent-api', () => ({
  useAgents: () => ({ data: [] }),
}))

vi.mock('@/hooks/use-bug-report-api', () => ({
  useSubmitBugReport: () => ({ mutateAsync: vi.fn() }),
}))

vi.mock('@/hooks/use-board-event-stream', () => ({
  useBoardEventStream: vi.fn(),
}))

vi.mock('@/components/chatbot/mission-created-card', () => ({ MissionCreatedCard: () => null }))
vi.mock('@/components/proactive/mission-suggestion-with-presence', () => ({ MissionSuggestionCard: () => null }))
vi.mock('@/components/missions/create-mission-modal', () => ({ CreateMissionModal: () => null }))
vi.mock('@/components/proactive/composer-with-suggestion', () => ({ MultimodalInput: () => null }))
vi.mock('@/components/voice/LiveVoiceMode', () => ({ LiveVoiceMode: () => null }))
vi.mock('@/components/voice/VoiceErrorBoundary', () => ({
  VoiceErrorBoundary: ({ children }: { children: ReactNode }) => <>{children}</>,
}))
vi.mock('@/components/voice/host-presence-orb', () => ({ HostPresenceOrb: () => null }))
vi.mock('@/components/ai-label/widget-ai-label', () => ({
  WidgetAiLabelFrame: ({ children }: { children: ReactNode }) => <>{children}</>,
}))
vi.mock('../artifact-viewer', () => ({
  ArtifactViewer: () => <div data-testid="mock-artifact-viewer" />,
}))

vi.mock('../message-with-receipts', () => ({
  MessageWithReceipts: ({
    message,
    onArtifactSelect,
  }: {
    message: ChatMessage
    onArtifactSelect?: (artifact: { id: string; title: string; kind: 'text'; content: string }) => void
  }) => (
    <div data-testid={`chat-message-${message.id}`}>
      <span>{message.content}</span>
      {onArtifactSelect && (
        <button
          type="button"
          onClick={() =>
            onArtifactSelect({ id: 'art-1', title: 'Draft', kind: 'text', content: 'Body' })
          }
        >
          Open artifact
        </button>
      )}
    </div>
  ),
}))

vi.mock('../widget-message', () => ({
  WidgetMessage: ({ message }: { message: ChatMessage }) => (
    <div data-testid={`widget-message-${message.id}`}>{message.content}</div>
  ),
}))

import {
  AUTO_REPLY_COMPLETE_STATUS,
  AUTO_THINKING_STATUS,
  ChatStatusAnnouncer,
} from '../chat-status-announcer'
import { Chat } from '../chat'
import { AutoWidget } from '../chat-widget'

const sampleUserMessage: ChatMessage = {
  id: 'msg-1',
  role: 'user',
  content: 'Summarize my open missions',
  parts: [{ type: 'text', text: 'Summarize my open missions' }],
}

beforeEach(() => {
  studioChatState.messages = [sampleUserMessage]
  studioChatState.status = 'ready'
  studioChatState.errorCode = null

  widgetChatState.messages = [sampleUserMessage]
  widgetChatState.isLoading = false

  workspaceStoreState.widgetIds = []
  workspaceStoreState.widgets = {}
  workspaceStoreState.activeWidgetId = null
})

afterEach(cleanup)

describe('ChatStatusAnnouncer', () => {
  it('stays silent on initial render and announces only busy transitions', () => {
    const { rerender } = render(<ChatStatusAnnouncer isBusy={false} />)

    const status = screen.getByRole('status')
    expect(status).toHaveAttribute('aria-live', 'polite')
    expect(status).toHaveAttribute('aria-atomic', 'true')
    expect(status).toHaveClass('sr-only')
    expect(status).toHaveTextContent('')

    // Transition: idle -> busy
    rerender(<ChatStatusAnnouncer isBusy={true} />)
    expect(status).toHaveTextContent(AUTO_THINKING_STATUS)

    // Repeated renders while still busy do not change the status text
    rerender(<ChatStatusAnnouncer isBusy={true} />)
    expect(status).toHaveTextContent(AUTO_THINKING_STATUS)

    // Transition: busy -> idle
    rerender(<ChatStatusAnnouncer isBusy={false} />)
    expect(status).toHaveTextContent(AUTO_REPLY_COMPLETE_STATUS)
  })
})

describe('Chat live regions', () => {
  it('exposes ARIA log semantics, toggles aria-busy, and announces status on the primary feed', () => {
    const { rerender } = render(<Chat id="chat-1" initialMessages={[sampleUserMessage]} />)

    const log = screen.getByRole('log', { name: 'Chat messages' })
    expect(log).toHaveAttribute('aria-live', 'polite')
    expect(log).toHaveAttribute('aria-relevant', 'additions')
    expect(log).toHaveAttribute('aria-busy', 'false')

    const status = screen.getByRole('status')
    expect(status).toHaveAttribute('aria-live', 'polite')
    expect(status).toHaveAttribute('aria-atomic', 'true')
    expect(status).toHaveTextContent('')

    studioChatState.status = 'streaming'
    rerender(<Chat id="chat-1" initialMessages={[sampleUserMessage]} />)
    expect(log).toHaveAttribute('aria-busy', 'true')
    expect(status).toHaveTextContent(AUTO_THINKING_STATUS)

    studioChatState.status = 'ready'
    rerender(<Chat id="chat-1" initialMessages={[sampleUserMessage]} />)
    expect(log).toHaveAttribute('aria-busy', 'false')
    expect(status).toHaveTextContent(AUTO_REPLY_COMPLETE_STATUS)
  })

  it('exposes ARIA log semantics on the split-screen canvas feed', () => {
    workspaceStoreState.widgetIds = ['widget-1']
    studioChatState.status = 'streaming'

    render(<Chat id="chat-canvas" initialMessages={[sampleUserMessage]} />)

    expect(screen.getByTestId('mock-canvas')).toBeInTheDocument()
    const log = screen.getByRole('log', { name: 'Chat messages' })
    expect(log).toHaveAttribute('aria-live', 'polite')
    expect(log).toHaveAttribute('aria-relevant', 'additions')
    expect(log).toHaveAttribute('aria-busy', 'true')
  })

  it('exposes ARIA log semantics on the legacy artifact viewer feed', () => {
    const { rerender } = render(<Chat id="chat-artifact" initialMessages={[sampleUserMessage]} />)

    fireEvent.click(screen.getByRole('button', { name: 'Open artifact' }))
    expect(screen.getByTestId('mock-artifact-viewer')).toBeInTheDocument()

    const log = screen.getByRole('log', { name: 'Chat messages' })
    expect(log).toHaveAttribute('aria-live', 'polite')
    expect(log).toHaveAttribute('aria-relevant', 'additions')
    expect(log).toHaveAttribute('aria-busy', 'false')

    studioChatState.status = 'streaming'
    rerender(<Chat id="chat-artifact" initialMessages={[sampleUserMessage]} />)
    expect(log).toHaveAttribute('aria-busy', 'true')
  })
})

describe('The first-run card in the chat (PRD-315 5.6)', () => {
  const card = () => screen.queryByRole('button', { name: 'Close the card' })

  it('sits with the message box, not over the conversation, and stays closed when the layout changes', () => {
    const { rerender } = render(<Chat id="chat-card" initialMessages={[sampleUserMessage]} />)
    expect(screen.getByTestId('chat-composer')).toContainElement(card())
    expect(screen.getByRole('log', { name: 'Chat messages' })).not.toContainElement(card())
    expect(card()?.closest('.fixed')).toBeNull()

    workspaceStoreState.widgetIds = ['widget-1']
    rerender(<Chat id="chat-card" initialMessages={[sampleUserMessage]} />)
    expect(screen.getByTestId('mock-canvas')).toBeInTheDocument()
    expect(screen.getByTestId('chat-composer')).toContainElement(card())

    fireEvent.click(screen.getByRole('button', { name: 'Close the card' }))
    workspaceStoreState.widgetIds = []
    rerender(<Chat id="chat-card" initialMessages={[sampleUserMessage]} />)
    expect(screen.queryByTestId('mock-canvas')).toBeNull()
    expect(card()).toBeNull()
  })
})

describe('AutoWidget live regions', () => {
  it('exposes ARIA log semantics, toggles aria-busy, announces status, and hides loading icon', async () => {
    const { rerender } = render(<AutoWidget visible />)

    fireEvent.click(screen.getByRole('button', { name: 'Ask Auto' }))

    const log = await screen.findByRole('log', { name: 'Auto chat messages' })
    expect(log).toHaveAttribute('aria-live', 'polite')
    expect(log).toHaveAttribute('aria-relevant', 'additions')
    expect(log).toHaveAttribute('aria-busy', 'false')

    const status = screen.getByRole('status')
    expect(status).toHaveAttribute('aria-live', 'polite')
    expect(status).toHaveAttribute('aria-atomic', 'true')
    expect(status).toHaveTextContent('')

    widgetChatState.isLoading = true
    rerender(<AutoWidget visible />)

    expect(log).toHaveAttribute('aria-busy', 'true')
    expect(status).toHaveTextContent(AUTO_THINKING_STATUS)

    const spinner = log.querySelector('svg.animate-spin')
    expect(spinner).not.toBeNull()
    expect(spinner).toHaveAttribute('aria-hidden', 'true')

    widgetChatState.isLoading = false
    rerender(<AutoWidget visible />)

    expect(log).toHaveAttribute('aria-busy', 'false')
    expect(status).toHaveTextContent(AUTO_REPLY_COMPLETE_STATUS)
  })
})
