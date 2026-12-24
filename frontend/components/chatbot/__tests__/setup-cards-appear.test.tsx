/**
 * PRD-319 US-108: setup cards appear when they are due.
 *
 * Auto moves the setup stage on the server during a reply. The chat reads the workspace again, quietly, when a reply
 * ends and when the window regains focus: no "loading", no error, and never over a switch of workspace.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import type { ChatMessage } from '@/types'

const studioChatState = {
  messages: [] as ChatMessage[],
  status: 'idle' as 'idle' | 'streaming' | 'error',
  setMessages: vi.fn(),
  sendMessage: vi.fn(),
  stop: vi.fn(),
  reload: vi.fn(),
  errorCode: null as string | null,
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

vi.mock('@/lib/chat/use-studio-chat', () => ({ useStudioChat: () => studioChatState }))
vi.mock('@/lib/auth-hooks', () => ({
  useAuth: () => ({ isSignedIn: true, getToken: async () => null }),
  useOrganization: () => ({ organization: null }),
  useUser: () => ({ user: { firstName: 'Alex' } }),
}))
vi.mock('@/lib/auth/client-session-cleanup', () => ({ resetNonQueryWorkspaceStores: vi.fn() }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/chat',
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

vi.mock('@/stores/workspace-store', () => {
  const hook = (selector: (s: typeof workspaceStoreState) => unknown) =>
    selector(workspaceStoreState)
  hook.getState = () => workspaceStoreState
  return { useWorkspaceStore: hook }
})

vi.mock('@/components/workspace', () => ({
  Canvas: () => <div data-testid="mock-canvas" />,
}))

vi.mock('@/components/onboarding/onboarding-opener', () => ({ OnboardingOpener: () => null }))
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

// The real first-run card and connect cards; what they stand beside is stubbed.
vi.mock('@/components/local/first-run-nudge', () => ({
  FirstRunNudge: ({ otherwise }: { otherwise: ReactNode }) => <>{otherwise}</>,
}))
vi.mock('@/components/onboarding/low-credits-banner', () => ({
  LowCreditsBanner: ({ otherwise }: { otherwise: ReactNode }) => <>{otherwise}</>,
}))
vi.mock('@/components/onboarding/setup-checklist-card', () => ({ SetupChecklistCard: () => <p>The checklist</p> }))
vi.mock('@/components/onboarding/connect-app-card', () => ({
  ConnectAppCard: ({ appName }: { appName: string }) => <p>Connect {appName}</p>,
}))
vi.mock('@/hooks/use-tools-api', () => ({
  useWorkspaceApps: () => ({ data: { needs_connecting: [{ app_name: 'SHOPIFY' }] } }),
}))
import { WorkspaceProvider, useWorkspace } from '@/components/workspace-provider'
import { Chat } from '../chat'

const user: ChatMessage = { id: 'msg-1', role: 'user', content: 'Set me up', parts: [{ type: 'text', text: 'Set me up' }] }

/** What /api/workspaces/current answers for one workspace. */
function answer(id: string, stage: string) {
  return { ok: true, status: 200, json: async () => ({ id, name: id, settings: {}, onboarding: { stage } }) }
}

let stage = 'proposal'
const serve = async (_url: string, init?: RequestInit) =>
  answer((init?.headers as Record<string, string>)['X-Workspace-ID'] ?? 'ws-1', stage)
const fetchMock = vi.fn(serve)

/** An answer the test lets go when it chooses. */
function held() {
  let release!: (value: ReturnType<typeof answer>) => void
  const promise = new Promise<ReturnType<typeof answer>>((resolve) => { release = resolve })
  fetchMock.mockImplementationOnce(() => promise)
  return release
}

let seen!: ReturnType<typeof useWorkspace>
let states: string[] = []
function Probe() {
  seen = useWorkspace()
  states.push(`${seen.isLoading}:${seen.error?.message ?? ''}`)
  return null
}

const tick = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)) })

async function open(first: string) {
  stage = first
  const client = new QueryClient()
  const page = () => (
    <QueryClientProvider client={client}>
      <WorkspaceProvider>
        <Probe />
        <Chat id="chat-1" initialMessages={[user]} />
      </WorkspaceProvider>
    </QueryClientProvider>
  )
  const view = render(page())
  await waitFor(() => expect(seen.workspace?.onboarding?.stage).toBe(first))
  fetchMock.mockClear()
  states = []
  const reply = async () => {
    studioChatState.status = 'streaming'
    view.rerender(page())
    studioChatState.status = 'idle'
    view.rerender(page())
    await tick()
  }
  return { ...view, reply }
}

const focus = async () => {
  act(() => { window.dispatchEvent(new Event('focus')) })
  await tick()
}
const card = () => screen.queryByText('Connect SHOPIFY')

beforeEach(() => {
  localStorage.clear()
  studioChatState.messages = [user]
  studioChatState.status = 'idle'
  fetchMock.mockReset()
  fetchMock.mockImplementation(serve)
  globalThis.fetch = fetchMock as unknown as typeof fetch
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Setup cards appear when they are due (PRD-319 US-108)', () => {
  it('draws the connect card after the reply that starts building, with the chat still mounted', async () => {
    const { reply } = await open('proposal')
    const log = screen.getByRole('log', { name: 'Chat messages' })
    expect(card()).toBeNull()

    stage = 'building'
    await reply()

    await waitFor(() => expect(card()).toBeInTheDocument())
    expect(screen.getByRole('log', { name: 'Chat messages' })).toBe(log)
    expect(states.every((state) => state === 'false:')).toBe(true)
  })

  it('shows the checklist after the reply that ends setup, and then asks nothing more', async () => {
    const { reply } = await open('building')

    stage = 'completed'
    await reply()
    await waitFor(() => expect(screen.getByText('The checklist')).toBeInTheDocument())

    fetchMock.mockClear()
    await reply()
    await focus()
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it.each(['completed', 'skipped'])('sends no request for a workspace whose setup is %s', async (finished) => {
    const { reply } = await open(finished)

    await reply()
    await focus()

    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('reads again when the window regains focus, one read at a time', async () => {
    await open('proposal')
    const release = held()

    await focus()
    await focus()
    await focus()
    expect(fetchMock).toHaveBeenCalledTimes(1)

    await act(async () => release(answer('ws-1', 'building')))
    await waitFor(() => expect(card()).toBeInTheDocument())
  })

  it('keeps the newer of two reads when the older answers last', async () => {
    const { reply } = await open('proposal')
    const release = held()
    await focus()

    stage = 'building'
    await reply()
    await waitFor(() => expect(card()).toBeInTheDocument())
    await act(async () => release(answer('ws-1', 'proposal')))
    await tick()

    expect(card()).toBeInTheDocument()
  })

  it('asks nothing while a switch of workspace is under way', async () => {
    const { reply } = await open('proposal')
    const release = held()
    let switched!: Promise<boolean>
    await act(async () => { switched = seen.switchWorkspace!('ws-2') })

    await reply()
    await focus()
    expect(fetchMock).toHaveBeenCalledTimes(1)

    await act(async () => release(answer('ws-2', 'teach')))
    expect(await switched).toBe(true)
    expect(seen.workspace?.id).toBe('ws-2')
  })

  it('changes nothing when a switch starts before the quiet read answers', async () => {
    const { reply } = await open('proposal')
    const release = held()
    await reply()
    const releaseSwitch = held()
    let switched!: Promise<boolean>
    await act(async () => { switched = seen.switchWorkspace!('ws-2') })

    await act(async () => release(answer('ws-1', 'building')))
    await tick()
    expect(seen.workspace?.onboarding?.stage).toBe('proposal')

    await act(async () => releaseSwitch(answer('ws-2', 'teach')))
    expect(await switched).toBe(true)
    expect(seen.workspace?.id).toBe('ws-2')
    expect(seen.workspace?.onboarding?.stage).toBe('teach')
    expect(localStorage.getItem('last_active_workspace')).toBe('ws-2')
  })

  it.each([
    ['cannot be reached', () => Promise.reject(new Error('offline'))],
    ['answers with an error', async () => ({ ok: false, status: 500, json: async () => ({}) })],
    ['answers for another workspace', async () => answer('ws-9', 'building')],
  ])('leaves the page as it was when the server %s', async (_case, respond) => {
    vi.spyOn(console, 'warn').mockImplementation(() => {})
    const { reply } = await open('proposal')
    fetchMock.mockImplementationOnce(respond as never)

    await reply()

    expect(seen.workspace?.id).toBe('ws-1')
    expect(seen.workspace?.onboarding?.stage).toBe('proposal')
    expect(states.every((state) => state === 'false:')).toBe(true)
    expect(localStorage.getItem('last_active_workspace')).toBe('ws-1')
  })

  it('stops listening once the chat is gone', async () => {
    const { unmount } = await open('proposal')
    unmount()

    await focus()

    expect(fetchMock).not.toHaveBeenCalled()
  })
})
