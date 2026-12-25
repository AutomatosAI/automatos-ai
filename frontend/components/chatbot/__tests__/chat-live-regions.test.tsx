import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { PresenceContext } from 'framer-motion'
import { useContext, type ReactNode } from 'react'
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
}

interface ChatHookOptions {
  readonly onData: (part: { type: string; data: unknown }) => void
  readonly onChatIdUpdate: (chatId: string) => void
}
/** What the chat hands its hook, and how often it draws. */
const chatHook = vi.hoisted(() => ({ draws: 0, options: null as unknown as ChatHookOptions }))

vi.mock('@/lib/chat/use-studio-chat', () => ({
  useStudioChat: (options: ChatHookOptions) => {
    chatHook.draws += 1
    chatHook.options = options
    return studioChatState
  },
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

vi.mock('@/hooks/use-refresh-history-on-turn-end', () => ({ useRefreshHistoryOnTurnEnd: vi.fn(), useRefreshAgentsOnTurnEnd: vi.fn() }))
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
  updateChatTitle: vi.fn(() => new Promise(() => {})), // the title never arrives: not this test's concern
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

const canvas = vi.hoisted(() => ({ fetched: 0, unreachable: false }))
vi.mock('@/components/workspace', () => {
  canvas.fetched += 1
  const Canvas = () => <div data-testid="mock-canvas" />
  return {
    get Canvas() {
      if (canvas.unreachable) throw new Error('offline')
      return Canvas
    },
  }
})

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
// Fetched only when a plan is launched; it shows the words it was first given, as the real form does.
const missionModal = vi.hoisted(() => ({ fetched: 0 }))
vi.mock('@/components/missions/create-mission-modal', async () => {
  missionModal.fetched += 1
  const { useState } = await import('react')
  function CreateMissionModal({ open, initialDescription }: { open: boolean; initialDescription?: string }) {
    const [description] = useState(initialDescription)
    return open ? <div role="dialog">{description}</div> : null
  }
  return { CreateMissionModal }
})
// The box keeps its own words, as the real one does: a box that is drawn anew is empty.
vi.mock('@/components/proactive/composer-with-suggestion', () => ({
  MultimodalInput: () => <textarea aria-label="Message" />,
}))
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
  MessageWithReceipts: function Message({
    message,
    regenerate,
    onArtifactSelect,
    onLaunchAsMission,
  }: {
    message: ChatMessage
    regenerate?: () => void
    onArtifactSelect?: (artifact: { id: string; title: string; kind: 'text'; content: string }) => void
    onLaunchAsMission?: (content: string) => void
  }) {
    const inPresence = useContext(PresenceContext) !== null
    return (
      <div data-testid={`chat-message-${message.id}`} data-in-presence={String(inPresence)}>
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
        {regenerate && <button type="button" onClick={regenerate}>Regenerate {message.id}</button>}
        <button type="button" onClick={() => onLaunchAsMission?.(message.content)}>
          Launch as a Mission
        </button>
      </div>
    )
  },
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
import { VOICE_LIVE_ASSISTANT_ID, withLiveVoiceTurn } from '@/lib/chat/live-voice-turns'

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

// The widget's panel is fetched when it opens: fetched here first, so no test waits for the file.
beforeAll(async () => {
  await import('../chat-widget-panel')
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  canvas.unreachable = false
})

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
  it('does not fetch the canvas for a chat that has nothing on it', () => {
    render(<Chat id="chat-1" onChatIdAssigned={vi.fn()} initialMessages={[sampleUserMessage]} />)
    expect(canvas.fetched).toBe(0)
  })

  // Before any test that shows the canvas: its code is kept once it is there.
  it('lets the person close the canvas when its code cannot be fetched', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    canvas.unreachable = true
    workspaceStoreState.widgetIds = ['widget-1']
    render(<Chat id="chat-offline" onChatIdAssigned={vi.fn()} initialMessages={[sampleUserMessage]} />)

    fireEvent.click(await screen.findByRole('button', { name: 'Close' }))
    expect(workspaceStoreState.clearWidgets).toHaveBeenCalledTimes(1)
  })

  it('exposes ARIA log semantics, toggles aria-busy, and announces status on the primary feed', () => {
    const { rerender } = render(<Chat id="chat-1" onChatIdAssigned={vi.fn()} initialMessages={[sampleUserMessage]} />)

    const log = screen.getByRole('log', { name: 'Chat messages' })
    expect(log).toHaveAttribute('aria-live', 'polite')
    expect(log).toHaveAttribute('aria-relevant', 'additions')
    expect(log).toHaveAttribute('aria-busy', 'false')

    const status = screen.getByRole('status')
    expect(status).toHaveAttribute('aria-live', 'polite')
    expect(status).toHaveAttribute('aria-atomic', 'true')
    expect(status).toHaveTextContent('')

    studioChatState.status = 'streaming'
    rerender(<Chat id="chat-1" onChatIdAssigned={vi.fn()} initialMessages={[sampleUserMessage]} />)
    expect(log).toHaveAttribute('aria-busy', 'true')
    expect(status).toHaveTextContent(AUTO_THINKING_STATUS)

    studioChatState.status = 'ready'
    rerender(<Chat id="chat-1" onChatIdAssigned={vi.fn()} initialMessages={[sampleUserMessage]} />)
    expect(log).toHaveAttribute('aria-busy', 'false')
    expect(status).toHaveTextContent(AUTO_REPLY_COMPLETE_STATUS)
  })

  it('exposes ARIA log semantics on the split-screen canvas feed', async () => {
    workspaceStoreState.widgetIds = ['widget-1']
    studioChatState.status = 'streaming'

    render(<Chat id="chat-canvas" onChatIdAssigned={vi.fn()} initialMessages={[sampleUserMessage]} />)

    expect(await screen.findByTestId('mock-canvas')).toBeInTheDocument()
    const log = screen.getByRole('log', { name: 'Chat messages' })
    expect(log).toHaveAttribute('aria-live', 'polite')
    expect(log).toHaveAttribute('aria-relevant', 'additions')
    expect(log).toHaveAttribute('aria-busy', 'true')
  })

  it('exposes ARIA log semantics on the legacy artifact viewer feed', () => {
    const { rerender } = render(<Chat id="chat-artifact" onChatIdAssigned={vi.fn()} initialMessages={[sampleUserMessage]} />)

    fireEvent.click(screen.getByRole('button', { name: 'Open artifact' }))
    expect(screen.getByTestId('mock-artifact-viewer')).toBeInTheDocument()

    const log = screen.getByRole('log', { name: 'Chat messages' })
    expect(log).toHaveAttribute('aria-live', 'polite')
    expect(log).toHaveAttribute('aria-relevant', 'additions')
    expect(log).toHaveAttribute('aria-busy', 'false')

    studioChatState.status = 'streaming'
    rerender(<Chat id="chat-artifact" onChatIdAssigned={vi.fn()} initialMessages={[sampleUserMessage]} />)
    expect(log).toHaveAttribute('aria-busy', 'true')
  })
})

describe('The first-run card in the chat (PRD-315 5.6)', () => {
  const card = () => screen.queryByRole('button', { name: 'Close the card' })

  it('sits with the message box, not over the conversation, and stays closed when the layout changes', async () => {
    const { rerender } = render(<Chat id="chat-card" onChatIdAssigned={vi.fn()} initialMessages={[sampleUserMessage]} />)
    expect(screen.getByTestId('chat-composer')).toContainElement(card())
    expect(screen.getByRole('log', { name: 'Chat messages' })).not.toContainElement(card())
    expect(card()?.closest('.fixed')).toBeNull()

    workspaceStoreState.widgetIds = ['widget-1']
    rerender(<Chat id="chat-card" onChatIdAssigned={vi.fn()} initialMessages={[sampleUserMessage]} />)
    expect(await screen.findByTestId('mock-canvas')).toBeInTheDocument()
    expect(screen.getByTestId('chat-composer')).toContainElement(card())

    fireEvent.click(screen.getByRole('button', { name: 'Close the card' }))
    workspaceStoreState.widgetIds = []
    rerender(<Chat id="chat-card" onChatIdAssigned={vi.fn()} initialMessages={[sampleUserMessage]} />)
    expect(screen.queryByTestId('mock-canvas')).toBeNull()
    expect(card()).toBeNull()
  })
})

describe('What the chat draws', () => {
  const chat = (id: string, onNamed: (chatId: string) => void = vi.fn()) => (
    <Chat id={id} onChatIdAssigned={onNamed} initialMessages={[sampleUserMessage]} />
  )

  it('is not drawn again when the window changes size', () => {
    render(chat('chat-size'))
    const before = chatHook.draws
    act(() => {
      vi.stubGlobal('innerWidth', window.innerWidth + 200)
      window.dispatchEvent(new Event('resize'))
    })
    expect(chatHook.draws).toBe(before)
    vi.unstubAllGlobals()
  })

  it('draws its messages with no presence around them, which would draw every one again on each word of a reply', () => {
    render(chat('chat-presence'))
    expect(screen.getByTestId('chat-message-msg-1')).toHaveAttribute('data-in-presence', 'false')
  })

  it('takes the frames of what was remembered and how a workflow moves, which it draws nothing for', () => {
    render(chat('chat-quiet-frames'))
    const { onData } = chatHook.options
    expect(() => act(() => {
      onData({ type: 'memory-injected', data: { memories: [], totalMatched: 0 } })
      onData({ type: 'workflow-update', data: { workflowId: 'w1', status: 'running' } })
    })).not.toThrow()
  })

  it("files what the first reply's tools return under the name that reply gave the new chat", () => {
    const onNamed = vi.fn()
    workspaceStoreState.addWidget.mockClear()
    render(chat('', onNamed))
    // The first turn runs with the functions it started with.
    const firstTurn = chatHook.options

    act(() => firstTurn.onChatIdUpdate('chat-new'))
    act(() => firstTurn.onData({ type: 'tool-data', data: { terminal_output: { command: 'ls' } } }))

    expect(onNamed).toHaveBeenCalledWith('chat-new')
    expect(workspaceStoreState.addWidget.mock.calls[0][0].metadata.conversationId).toBe('chat-new')
  })
})

describe('Regenerate, which asks the newest question again', () => {
  const said = (id: string, role: 'user' | 'assistant', extra: Partial<ChatMessage> = {}): ChatMessage =>
    ({ id, role, content: id, parts: [{ type: 'text', text: id }], ...extra })
  const thread = [said('ask-1', 'user'), said('reply-1', 'assistant'), said('ask-2', 'user'), said('reply-2', 'assistant')]
  const background = said('verdict', 'assistant', { metadata: { source: 'Auto · background' } })
  const chat = () => <Chat id="chat-again" onChatIdAssigned={vi.fn()} />
  const offered = () => screen.queryAllByRole('button', { name: /^Regenerate / }).map((button) => button.textContent)

  it('is offered on the reply to that question only, in every layout', async () => {
    studioChatState.messages = thread
    const { rerender } = render(chat())
    expect(offered()).toEqual(['Regenerate reply-2'])

    workspaceStoreState.widgetIds = ['widget-1']
    rerender(chat())
    expect(await screen.findByTestId('mock-canvas')).toBeInTheDocument()
    expect(offered()).toEqual(['Regenerate reply-2'])

    workspaceStoreState.widgetIds = []
    rerender(chat())
    fireEvent.click(screen.getAllByRole('button', { name: 'Open artifact' })[0])
    expect(screen.getByTestId('mock-artifact-viewer')).toBeInTheDocument()
    expect(offered()).toEqual(['Regenerate reply-2'])
  })

  it('stays on that reply when Auto posts a background message after it', () => {
    studioChatState.messages = [...thread, background]
    render(chat())
    expect(offered()).toEqual(['Regenerate reply-2'])
  })

  it('is not offered on an older reply while the newest question has none', () => {
    studioChatState.messages = [...thread, said('ask-3', 'user')]
    render(chat())
    expect(offered()).not.toContain('Regenerate reply-2')
  })

  it('is offered nowhere while the words of a voice session come last, and again once they are gone', () => {
    studioChatState.messages = withLiveVoiceTurn(thread, { userText: 'And tomorrow?', agentText: 'Two meetings' })
    const { rerender } = render(chat())
    expect(screen.getByTestId(`chat-message-${VOICE_LIVE_ASSISTANT_ID}`)).toBeInTheDocument()
    expect(offered()).toEqual([])

    studioChatState.messages = thread
    rerender(chat())
    expect(offered()).toEqual(['Regenerate reply-2'])
  })
})

describe('What the person is writing', () => {
  const box = () => screen.getByRole<HTMLTextAreaElement>('textbox', { name: 'Message' })
  const chat = () => <Chat id="chat-words" onChatIdAssigned={vi.fn()} initialMessages={[sampleUserMessage]} />

  it('stays in the message box, with the focus, when a reply opens the canvas and when the canvas closes', async () => {
    const { rerender } = render(chat())
    fireEvent.change(box(), { target: { value: 'And the ones that are late' } })
    box().focus()

    workspaceStoreState.widgetIds = ['widget-1']
    rerender(chat())
    expect(await screen.findByTestId('mock-canvas')).toBeInTheDocument()
    expect(box()).toHaveValue('And the ones that are late')
    expect(box()).toHaveFocus()

    workspaceStoreState.widgetIds = []
    rerender(chat())
    expect(box()).toHaveValue('And the ones that are late')
    expect(box()).toHaveFocus()
  })

  it('stays when a document opens beside the chat, and from the empty chat to its first message', () => {
    studioChatState.messages = []
    const { rerender } = render(chat())
    fireEvent.change(box(), { target: { value: 'Next question' } })

    studioChatState.messages = [sampleUserMessage]
    rerender(chat())
    expect(box()).toHaveValue('Next question')

    fireEvent.click(screen.getByRole('button', { name: 'Open artifact' }))
    expect(screen.getByTestId('mock-artifact-viewer')).toBeInTheDocument()
    expect(box()).toHaveValue('Next question')
  })
})

describe('The Mission form in the chat', () => {
  it('is fetched for the first plan launched, and opens with the words of the plan launched last', async () => {
    const messages = [sampleUserMessage, { ...sampleUserMessage, id: 'msg-2', content: 'The second plan' }]
    studioChatState.messages = messages
    render(<Chat id="chat-plan" onChatIdAssigned={vi.fn()} initialMessages={messages} />)
    expect(missionModal.fetched).toBe(0)

    const [first, second] = screen.getAllByRole('button', { name: 'Launch as a Mission' })
    fireEvent.click(first)
    expect(await screen.findByRole('dialog')).toHaveTextContent('Summarize my open missions')
    fireEvent.click(second)
    expect(await screen.findByRole('dialog')).toHaveTextContent('The second plan')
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
