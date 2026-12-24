'use client'

import { useState, useEffect, useRef, useCallback } from 'react'
import { createPortal } from 'react-dom'
import { motion, AnimatePresence } from 'framer-motion'
import { toast } from 'sonner'
import { useRouter } from 'next/navigation'
import { useStudioChat as useChat } from '@/lib/chat/use-studio-chat' // PRD-256: + the turn's receipts; PRD-265: + the paused state on load
import { widgetsFromToolData } from '@/lib/chat/tool-widgets'
import { usePageContext } from '@/lib/page-context'
import { generateTitle } from '@/lib/utils'
import { updateChatTitle } from '@/lib/chat/api'
import { isLiveVoiceEntry } from '@/lib/chat/live-voice-turns'
import { provenanceOf } from '@/lib/chat/message-text'
import { apiClient } from '@/lib/api-client'
import { useUser } from '@/lib/auth-hooks'
import type { ChatMessage, VisibilityType, Artifact, AppUsage, RoutingInfo } from '@/types'

import { isSessionAgent, type Agent } from './agent-types'
import { MessageWithReceipts as Message } from './message-with-receipts' // PRD-256: the receipts above the reply
import { ChatStatusAnnouncer } from './chat-status-announcer'
import { ChatComposer } from './chat-composer'
import { ArtifactViewer } from './artifact-viewer'
import { ScrollToLatest } from './scroll-to-latest'
import { useLatestMessageScroll } from './use-latest-message-scroll'
import { useCanvasOpeners } from './use-canvas-openers'
import { useCodeCanvas } from './use-code-canvas'
import { lazyPart } from './lazy-part'
import { useKeptComposer } from './use-kept-composer'
import { useKeptSlot } from './use-kept-slot'
import { useToolSuggestions } from './use-tool-suggestions'
import { useSetupRefresh } from './use-setup-refresh'

// Widget Architecture (PRD-38.1)
import { useWorkspaceStore } from '@/stores/workspace-store'
import { useWorkspace } from '@/components/workspace-provider'
import { OnboardingOpener } from '@/components/onboarding/onboarding-opener'
import { FirstRunCard } from '@/components/onboarding/first-run-card'

// Resizable panels for chat + widget split
import { ResizablePanelGroup, ResizablePanel, ResizableHandle } from '@/components/ui/resizable'

// PRD-82A: Mission mode
import { useMissionStore } from '@/stores/mission-store'
import { useCreateMission } from '@/hooks/use-missions-api'
import { useAgents } from '@/hooks/use-agent-api'
import { MissionCreatedCard } from '@/components/chatbot/mission-created-card'
import { MissionSuggestionCard } from '@/components/proactive/mission-suggestion-with-presence' // PRD-268: the pinned suggestion hides while it is open

// PRD-207 S5: Auto Live — the wave renders as the chat's ambient BACKGROUND
// (alive only while someone speaks). Theme voice: the call is the host voice
// provider's (app/chat/layout.tsx); Live in the message box's menu
// (composer-menu.tsx), the strip above the box (chat-composer.tsx) and the wave
// read it, and the spoken words reach the thread through useChat
// (lib/chat/live-voice-turns.ts). The SSE lane also mounts here so
// voice/background messages land live (chat_changed → the useChat merge listener).
import { VoiceErrorBoundary } from '@/components/voice/VoiceErrorBoundary'
import { HostPresenceOrb as PresenceOrb } from '@/components/voice/host-presence-orb' // theme voice: the wave reads the host voice provider
import { useBoardEventStream } from '@/hooks/use-board-event-stream'
import { useChatSessionStore } from '@/stores/chat-session-store'
import { useIsMobile } from '@/hooks/use-mobile'

function CanvasLoading() {
  return (
    <div className="flex h-full items-center justify-center" role="status" aria-label="Loading canvas">
      <div className="h-6 w-6 animate-spin rounded-full border-2 border-primary border-t-transparent" />
    </div>
  )
}

// The canvas brings every widget with it (editor, tables, charts), so it is fetched when the first widget opens.
const Canvas = lazyPart(
  () => import('@/components/workspace').then((m) => m.Canvas),
  CanvasLoading,
  ({ onClose }) => onClose?.(),
)
const CreateMissionModal = lazyPart(
  () => import('@/components/missions/create-mission-modal').then((m) => m.CreateMissionModal),
  undefined,
  ({ onOpenChange }) => onOpenChange(false),
)

/** PRD-315 5.6: the first-run card's place, above the box. It scrolls inside itself when it is tall. */
const FIRST_RUN_CLASS = 'mb-3 flex max-h-[40vh] justify-center overflow-y-auto empty:hidden'

/**
 * Regenerate asks the newest question again, so only the reply that answers it offers that: the newest message, past
 * any that Auto posted in the background. None does while a voice session's words come last: they answer what was just
 * said aloud, which is not yet a message that can be asked again.
 */
function regenerableReplyId(messages: readonly ChatMessage[]): string | undefined {
  const newest = [...messages].reverse().find((message) => !provenanceOf(message))
  return newest && !isLiveVoiceEntry(newest) ? newest.id : undefined
}

export interface ChatProps {
  /** Empty for a new chat, until the server names it. */
  id: string
  /** A turn said which chat it belongs to: for a new chat, its first id. The chat stays mounted through it. */
  onChatIdAssigned: (chatId: string) => void
  initialMessages?: ChatMessage[]
  initialVisibilityType?: VisibilityType
  autoResume?: boolean
  initialLastContext?: AppUsage
  /** PRD-235 W2: open Code mode on this workspace-relative folder on mount (from /chat?repo=…) */
  initialCodeRoot?: string
  /** PRD-235 W2 S3: the ticket whose Claude Code session this Canvas follows (from /chat?ticket=…) */
  initialCodeTicket?: string
  /** PRD-239 S7 v2: open that ticket as a Runtime Canvas — explorer + its session in a terminal, fullscreen */
  initialCodeRuntime?: boolean
  /** PRD-237 S7: the server is still producing a reply (page reloaded mid-turn). */
  initialAwaitingReply?: boolean
}

export function Chat({
  id,
  onChatIdAssigned,
  initialMessages = [],
  initialVisibilityType = 'private',
  autoResume = false,
  initialLastContext,
  initialCodeRoot,
  initialCodeTicket,
  initialCodeRuntime = false,
  initialAwaitingReply = false,
}: ChatProps) {
  const [selectedArtifact, setSelectedArtifact] = useState<Artifact | null>(null)
  const [isArtifactViewerVisible, setIsArtifactViewerVisible] = useState(false)

  // Widget Architecture (PRD-38.1) - workspace store
  const widgetIds = useWorkspaceStore((s) => s.widgetIds)
  const addWidget = useWorkspaceStore((s) => s.addWidget)
  const clearWidgets = useWorkspaceStore((s) => s.clearWidgets)
  const hasWidgets = widgetIds.length > 0
  // PRD-246: a 35/65 split of a phone is neither a chat nor a canvas. Below 768
  // the canvas takes the whole screen and the chat waits behind a "Chat" control;
  // a "Canvas" pill brings it back. Widgets are untouched either way.
  const isPhone = useIsMobile()
  const [phoneCanvasOpen, setPhoneCanvasOpen] = useState(true)
  useEffect(() => {
    if (hasWidgets) setPhoneCanvasOpen(true)
  }, [hasWidgets])

  // US-015: SSE event dispatchers for memory & workflow widgets
  const dispatchMemoryInjected = useWorkspaceStore((s) => s.dispatchMemoryInjected)
  const dispatchMemoryStored = useWorkspaceStore((s) => s.dispatchMemoryStored)
  const dispatchWorkflowUpdate = useWorkspaceStore((s) => s.dispatchWorkflowUpdate)

  // PRD-82A: Mission mode + Plan mode
  const isMissionMode = useMissionStore((s) => s.isMissionMode)
  const setMissionMode = useMissionStore((s) => s.setMissionMode)
  const isPlanMode = useMissionStore((s) => s.isPlanMode)
  const setPlanMode = useMissionStore((s) => s.setPlanMode)
  const setActivePlanningMissionId = useMissionStore((s) => s.setActivePlanningMissionId)
  const activePlanningMissionId = useMissionStore((s) => s.activePlanningMissionId)
  const createMission = useCreateMission()
  const router = useRouter()

  // PRD-66: Workspace context for Code Canvas
  const { workspace } = useWorkspace()

  // The agent roster: a session agent opens its canvas instead of answering here
  const { data: agentsData } = useAgents()
  const agents = agentsData ?? []

  // Handler to close canvas and reset all overlay states
  const handleCloseCanvas = useCallback(() => {
    clearWidgets()
    setIsArtifactViewerVisible(false)
    setSelectedArtifact(null)
  }, [clearWidgets])

  // Plan → Mission launch state
  const [planMissionModalOpen, setPlanMissionModalOpen] = useState(false)
  // `launch` counts the launches: the form reads its first words once, so each plan gets a form of its own.
  const [planMissionContent, setPlanMissionContent] = useState<{ goal: string; description: string; launch: number } | null>(null)

  // PRD-125 Phase 1: Mission suggestion from AutoBrain complexity detection
  const [missionSuggestion, setMissionSuggestion] = useState<{
    goal: string
    complexity: string
    agentId?: number | string
  } | null>(null)

  const handleLaunchPlanAsMission = useCallback((content: string) => {
    // Extract first 2-3 sentences as goal, full content as description
    const sentences = content.split(/(?<=[.!?])\s+/).filter(Boolean)
    const goal = sentences.slice(0, 3).join(' ').slice(0, 200)
    setPlanMissionContent((previous) => ({ goal, description: content, launch: (previous?.launch ?? 0) + 1 }))
    setPlanMissionModalOpen(true)
  }, [])

  const [canvasWidth, setCanvasWidth] = useState(800)
  const [selectedAgentId, setSelectedAgentId] = useState<number | null>(null)
  const [visibilityType, setVisibilityType] = useState<VisibilityType>(initialVisibilityType)
  const [usage, setUsage] = useState<AppUsage | undefined>(initialLastContext)
  const [hasGeneratedTitle, setHasGeneratedTitle] = useState(false)

  // PRD-50: Agent name cache for routing indicators + last routing decision for corrections
  const agentNameCache = useRef<Record<number, string>>({})
  const lastRoutingDecision = useRef<{ requestId?: string; agentId?: number } | null>(null)

  // PRD-41: Get user for context-aware suggestions
  const { user } = useUser()

  const [activeChatId, setActiveChatId] = useState(id)
  // A new chat's id for the frames of its first reply: their handler was made before the id was known.
  const activeChatIdRef = useRef(id)

  // PRD-207 S6 (closing a PRD-205 gap): the chat page subscribes to the SSE
  // lane so chat_changed reaches the useChat merge listener HERE — not only
  // while Command Center happens to be open.
  useBoardEventStream(true)

  // PRD-235 W2: a deep link (/chat?repo=…) opens the Code Canvas on that folder once, and
  // while one is open the conversation is scoped to its folder (the server renders it as
  // the working scope for the workspace tools).
  const { root: codeRoot, open: openCodeCanvas, close: closeCodeCanvas, openSession } = useCodeCanvas(workspace?.id, activeChatId, {
    root: initialCodeRoot,
    ticketId: initialCodeTicket,
    runtime: initialCodeRuntime,
  })

  // PRD-221 S5: the main chat page sends its own page context too (page 'chat').
  const pageContext = usePageContext(codeRoot ? { selected: { type: 'repo', id: codeRoot } } : undefined)

  const { messages, setMessages, sendMessage, status, stop, reload, errorCode } = useChat({
    id: activeChatId,
    initialMessages,
    pageContext,
    // PRD-180 S3 (F035): no client model override. The model is no longer a
    // user-facing control (the backend ignored the selection), so routing is by
    // agent; with no agent the model resolves via the Auto tier server-side.
    selectedAgentId,
    missionMode: isMissionMode,
    planMode: isPlanMode,
    initialAwaitingReply,
    onData: (dataPart) => {
      if (dataPart.type === 'data-usage') {
        setUsage(dataPart.data)
      }

      // PRD-38.1: what the turn's tools returned opens on the canvas
      if (dataPart.type === 'tool-data' && dataPart.data) {
        widgetsFromToolData(dataPart.data, activeChatIdRef.current).forEach((widget) => addWidget(widget))
      }

      // US-015: Dispatch memory & workflow SSE events to workspace store
      if (dataPart.type === 'memory-injected' && dataPart.data) {
        dispatchMemoryInjected(dataPart.data)
      }
      if (dataPart.type === 'memory-stored' && dataPart.data) {
        dispatchMemoryStored(dataPart.data)
      }
      if (dataPart.type === 'workflow-update' && dataPart.data) {
        dispatchWorkflowUpdate(dataPart.data)
      }

      // PRD-125 Phase 1: Mission suggestion from AutoBrain
      if (dataPart.type === 'mission-suggestion' && dataPart.data) {
        setMissionSuggestion({
          goal: dataPart.data.goal,
          complexity: dataPart.data.complexity,
          agentId: dataPart.data.agent_id,
        })
      }
    },
    onChatIdUpdate: (newChatId) => {
      activeChatIdRef.current = newChatId
      setActiveChatId(newChatId)
      onChatIdAssigned(newChatId)
    },
    onRoutingDecision: (info: RoutingInfo) => {
      // Store for correction API
      lastRoutingDecision.current = { agentId: info.agentId }

      // Resolve agent name asynchronously if not cached
      if (!info.agentName && info.agentId && !agentNameCache.current[info.agentId]) {
        apiClient.request(`/api/agents/${info.agentId}`)
          .then((agent: any) => {
            const name = agent?.name || `Agent #${info.agentId}`
            agentNameCache.current[info.agentId] = name
            // Update all messages with this agent's routing info to include name
            setMessages(prev =>
              prev.map(m =>
                m.routingInfo?.agentId === info.agentId && !m.routingInfo.agentName
                  ? { ...m, routingInfo: { ...m.routingInfo, agentName: name } }
                  : m
              )
            )
          })
          .catch(() => {
            // Silently fail — indicator will show "Agent #id" instead
          })
      } else if (agentNameCache.current[info.agentId]) {
        // Already cached — update immediately
        setMessages(prev =>
          prev.map(m =>
            m.routingInfo?.agentId === info.agentId && !m.routingInfo.agentName
              ? { ...m, routingInfo: { ...m.routingInfo, agentName: agentNameCache.current[info.agentId] } }
              : m
          )
        )
      }
    },
  })

  // PRD-82A US-008: Handle /mission slash command + US-003: Mission mode intercept
  const handleSendMessage = useCallback(
    (message: any) => {
      // PRD-125: Clear stale mission suggestion on new message
      setMissionSuggestion(null)

      const text = typeof message === 'string' ? message : message?.content
      const trimmedText = text?.trim() ?? ''

      // US-008: /mission slash command takes priority over mission mode
      if (trimmedText.toLowerCase().startsWith('/mission ')) {
        const goal = trimmedText.slice(9).trim()
        if (!goal) return

        createMission.mutate(
          { goal },
          {
            onSuccess: (mission) => {
              setActivePlanningMissionId(mission.id)
              setMissionMode(false)
              toast.success('Mission created — plan is being generated')
            },
            onError: (err) => {
              toast.error(err.message || 'Failed to create mission')
            },
          }
        )
        return
      }

      // US-003: Mission mode — route through normal chat with missionMode flag
      // Auto will converse about the mission, then create via /mission command
      sendMessage(message)
    },
    [sendMessage, createMission, setActivePlanningMissionId, setMissionMode]
  )

  useSetupRefresh(status) // PRD-319 US-108: the setup cards follow the stage Auto moves

  // PRD-50: Handle agent change — fire correction API when overriding auto-routed agent
  const handleAgentChange = useCallback((newAgentId: number | null) => {
    const prev = lastRoutingDecision.current
    // PRD-239 S7 v2: a session agent opens its Runtime Canvas; the composer stays on Auto.
    if (newAgentId && isSessionAgent(agents.find((a) => a.id === newAgentId) as unknown as Agent | undefined)) {
      void openSession(newAgentId)
      return
    }
    setSelectedAgentId(newAgentId)

    // If user selects a specific agent after an auto-route, record the correction
    if (newAgentId && prev?.agentId && newAgentId !== prev.agentId) {
      // Find the most recent message with a routing request ID
      const routedMessage = [...messages].reverse().find(m => m.routingInfo?.requestId)
      const requestId = routedMessage?.routingInfo?.requestId
      if (requestId) {
        apiClient.post('/api/routing/corrections', {
          request_id: requestId,
          correct_agent_id: newAgentId,
        }).catch((err) => {
          console.warn('[Routing] Failed to record correction:', err)
        })
      }
    }
  }, [messages, agents, openSession])

  // PRD-315 2.13: at the latest message, in whichever layout below lists them
  const { scroller, atLatest, goToLatest } = useLatestMessageScroll({
    firstMessageId: messages[0]?.id, latestMessageId: messages[messages.length - 1]?.id, sending: status === 'streaming',
  })

  // Generate title
  useEffect(() => {
    if (!hasGeneratedTitle && messages.length >= 2 && activeChatId) {
      const firstUserMessage = messages.find(m => m.role === 'user')
      if (firstUserMessage && firstUserMessage.parts) {
        const textPart = firstUserMessage.parts.find(p => p.type === 'text')
        if (textPart && 'text' in textPart) {
          const title = generateTitle(textPart.text)
          // PRD-237: the tab's label follows. It is the title the backend kept: a renamed chat keeps its name (PRD-315 5.1).
          updateChatTitle(activeChatId, title)
            .then((kept) => useChatSessionStore.getState().setTitles({ [activeChatId]: kept }))
            .catch(console.error)
          setHasGeneratedTitle(true)
        }
      }
    }
  }, [messages, activeChatId, hasGeneratedTitle])

  // PRD-40/41: the suggestions for one of the picked agent's tools
  const suggestions = useToolSuggestions({ chatId: activeChatId || id, userId: user?.id, onSend: handleSendMessage })

  // Handle selections
  const handleArtifactSelect = useCallback((artifact: Artifact) => {
    setSelectedArtifact(artifact)
    setIsArtifactViewerVisible(true)
  }, [])

  const { openCode, openDocument, openDatabaseResult } = useCanvasOpeners(activeChatId)

  const regenerableId = regenerableReplyId(messages)

  const isTyping = status === 'streaming'
  const hasSentMessage = messages.length > 0

  const showWelcomeCard = !hasSentMessage && !isTyping
  // PRD-222 US-012: for a brand-new workspace Auto makes the first move — the
  // onboarding opener replaces the generic greeting (and the "where did we
  // leave off?" resume, which has nothing to resume) in the empty chat state.
  const isOnboardingOpener = workspace?.onboarding?.stage === 'not_started'

  // PRD-315 5.6: one setup, key or credit card at a time, above the message box of whichever
  // layout is on screen. Drawn once, so a card the person closed stays closed in the next one.
  const firstRun = useKeptSlot(FIRST_RUN_CLASS)

  const showCodeCanvas = () => {
    openCodeCanvas()
    setPhoneCanvasOpen(true)
  }

  // One message box for every layout below: its words and attachments stay when the layout changes.
  const composer = useKeptComposer()
  const composerBox = (
    <ChatComposer
      firstRunSlot={firstRun.slot}
      onOpenCanvas={hasWidgets && isPhone ? () => setPhoneCanvasOpen(true) : undefined}
      suggestions={suggestions.bar}
      chatId={activeChatId}
      status={status}
      stop={stop}
      sendMessage={handleSendMessage}
      setMessages={setMessages}
      selectedAgentId={selectedAgentId}
      onAgentChange={handleAgentChange}
      selectedVisibilityType={visibilityType}
      usage={usage}
      onToolIconClick={suggestions.ask}
      codeOn={codeRoot !== null}
      planOn={isPlanMode}
      missionOn={isMissionMode}
      onCodeClick={showCodeCanvas}
      onCodeOff={closeCodeCanvas}
      onPlanClick={() => setPlanMode(!isPlanMode)}
      onMissionClick={() => router.push('/assignments?tab=missions')}
      onMissionOff={() => setMissionMode(false)}
    />
  )

  return (
    <>
      <ChatStatusAnnouncer isBusy={isTyping} />
      {firstRun.host && createPortal(<FirstRunCard errorCode={errorCode} />, firstRun.host)}
      {composer.host && createPortal(composerBox, composer.host)}
      {/* PRD-38.1: Widget Canvas Layout - shows when widgets exist */}
      {hasWidgets && (!isPhone || phoneCanvasOpen) && (
        <div className="fixed top-0 left-0 z-50 h-screen w-screen bg-background">
          {isPhone ? (
            <div className="flex h-full flex-col">
              <div className="flex shrink-0 items-center gap-2 border-b border-border px-2 py-1.5">
                <button
                  type="button"
                  onClick={() => setPhoneCanvasOpen(false)}
                  className="rounded px-2 py-1 text-xs font-medium text-muted-foreground hover:text-foreground"
                >
                  ← Chat
                </button>
              </div>
              <div className="min-h-0 flex-1 overflow-hidden">
                <Canvas width={canvasWidth} onClose={handleCloseCanvas} />
              </div>
            </div>
          ) : (
          <ResizablePanelGroup direction="horizontal" className="h-full">
            {/* Chat Column - LEFT (resizable, default 35%, min 20%) */}
            <ResizablePanel defaultSize={35} minSize={20} maxSize={60}>
              <div className="relative h-full bg-muted dark:bg-background border-r border-border/50 overflow-hidden">
                <div className="flex h-full flex-col items-center justify-between min-w-0">
                  {/* Messages */}
                  <div
                    {...scroller}
                    role="log"
                    aria-live="polite"
                    aria-relevant="additions"
                    aria-busy={isTyping}
                    aria-label="Chat messages"
                    className="flex-1 w-full overflow-y-scroll overflow-x-hidden overscroll-contain"
                  >
                    <div className="mx-auto flex min-w-0 flex-col gap-4 px-4 py-4 md:gap-6 break-words">
                      {messages.map((message, index) => (
                        <Message
                          key={message.id}
                          chatId={activeChatId}
                          message={message}
                          isLoading={isTyping && index === messages.length - 1}
                          setMessages={setMessages}
                          regenerate={message.id === regenerableId ? reload : undefined}
                          onArtifactSelect={handleArtifactSelect}
                          onLaunchAsMission={handleLaunchPlanAsMission}
                          onCodeSelect={openCode}
                          onDocumentSelect={openDocument}
                          onDatabaseSelect={openDatabaseResult}
                        />
                      ))}

                      {/* PRD-125 Phase 1: Mission suggestion card */}
                      {missionSuggestion && !activePlanningMissionId && (
                        <motion.div
                          initial={{ opacity: 0, y: 10 }}
                          animate={{ opacity: 1, y: 0 }}
                          transition={{ duration: 0.3 }}
                        >
                          <MissionSuggestionCard
                            goal={missionSuggestion.goal}
                            complexity={missionSuggestion.complexity}
                            agentId={missionSuggestion.agentId}
                            chatId={activeChatId}
                            recentMessages={messages.slice(-5).map(m => { const textPart = m.parts?.find(p => p.type === 'text'); return { role: m.role, content: textPart && 'text' in textPart ? textPart.text : '' } })}
                          />
                        </motion.div>
                      )}

                      {/* PRD-82A: Inline mission card after creation */}
                      {activePlanningMissionId && (
                        <motion.div
                          initial={{ opacity: 0, y: 10 }}
                          animate={{ opacity: 1, y: 0 }}
                          transition={{ duration: 0.3 }}
                        >
                          <MissionCreatedCard missionId={activePlanningMissionId} />
                        </motion.div>
                      )}
                    </div>
                  </div>

                  {/* Input at bottom of chat column */}
                  <div ref={composer.slot} className="relative w-full px-4 pb-4" />
                </div>
              </div>
            </ResizablePanel>

            <ResizableHandle withHandle />

            {/* PRD-38.1: Widget Canvas - RIGHT side (resizable) */}
            <ResizablePanel defaultSize={65} minSize={30}>
              <div className="relative z-10 flex h-full flex-col bg-background">
                <div className="flex-1 overflow-hidden">
                  <Canvas width={canvasWidth} onClose={handleCloseCanvas} />
                </div>
              </div>
            </ResizablePanel>
          </ResizablePanelGroup>
          )}
        </div>
      )}

      {/* Legacy Artifact Viewer overlay - for backward compatibility */}
      <AnimatePresence>
        {isArtifactViewerVisible && selectedArtifact && !hasWidgets && (
          <motion.div
            initial={{ opacity: 1 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0, transition: { delay: 0.4 } }}
            className="fixed top-0 left-0 z-50 h-screen w-screen bg-background"
          >
            <ResizablePanelGroup direction="horizontal" className="h-full">
              <ResizablePanel defaultSize={35} minSize={20} maxSize={60}>
                <div className="relative h-full bg-muted dark:bg-background overflow-hidden">
                  <div className="flex h-full flex-col min-w-0">
                    <div
                      {...scroller}
                      role="log"
                      aria-live="polite"
                      aria-relevant="additions"
                      aria-busy={isTyping}
                      aria-label="Chat messages"
                      className="flex-1 w-full overflow-y-scroll overflow-x-hidden"
                    >
                      <div className="flex flex-col gap-4 px-4 py-4 min-w-0 break-words">
                        {messages.map((message, index) => (
                          <Message
                            key={message.id}
                            chatId={activeChatId}
                            message={message}
                            isLoading={isTyping && index === messages.length - 1}
                            setMessages={setMessages}
                            regenerate={message.id === regenerableId ? reload : undefined}
                            onArtifactSelect={handleArtifactSelect}
                          onLaunchAsMission={handleLaunchPlanAsMission}
                            onCodeSelect={openCode}
                            onDocumentSelect={openDocument}
                            onDatabaseSelect={openDatabaseResult}
                          />
                        ))}
                      </div>
                    </div>
                    <div ref={composer.slot} className="px-4 pb-4" />
                  </div>
                </div>
              </ResizablePanel>

              <ResizableHandle withHandle />

              <ResizablePanel defaultSize={65} minSize={30}>
                <div className="flex-1 h-full overflow-y-scroll bg-background">
                  <ArtifactViewer
                    artifact={selectedArtifact}
                    onClose={() => {
                      setIsArtifactViewerVisible(false)
                      setSelectedArtifact(null)
                    }}
                  />
                </div>
              </ResizablePanel>
            </ResizablePanelGroup>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Normal chat view - NO widgets */}
      {(!hasWidgets || (isPhone && !phoneCanvasOpen)) && !isArtifactViewerVisible && (
        <div className="relative flex flex-col bg-transparent" style={{ height: '100%', width: '100%', minHeight: 0 }}>
          {/* PRD-207/208: the room itself — the wave is the chat's living
              full-bleed background (Gerard's reference set, brand gold).
              State intensity, envelopes, and the text-protecting vignette
              live INSIDE PresenceOrb; the wave sinks lower when the thread
              is on screen so words own the upper field. */}
              <motion.div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 z-0 overflow-hidden"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.5 }}
              >
                <VoiceErrorBoundary>
                  <PresenceOrb
                    horizon={showWelcomeCard ? 0.56 : 0.74}
                  />
                </VoiceErrorBoundary>
              </motion.div>

          {/* Clean welcome state — greeting + chat input */}
          {showWelcomeCard && (
            // Centred by its first and last child's margins, so a short screen scrolls to the top of it too
            <div className="relative z-10 flex min-h-0 flex-1 flex-col items-center overflow-y-auto px-4 py-10 md:py-16 [&>:first-child]:mt-auto [&>:last-child]:mb-auto">
              {/* PRD-222 US-012: on a brand-new workspace Auto makes the first
                  move — the opener self-hides once onboarding has moved past
                  not_started, so the generic greeting takes over. */}
              <OnboardingOpener />

              {/* Personal greeting */}
              {!isOnboardingOpener && (
              <motion.div
                className="w-full max-w-3xl md:max-w-4xl text-center mb-8"
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.5 }}
              >
                <h1 className="text-3xl md:text-4xl font-semibold tracking-tight text-foreground/90">
                  Hey{user?.firstName ? <> <span className="gradient-text">{user.firstName}</span></> : ''}, what can I do for you today?
                </h1>
              </motion.div>
              )}

              {/* PRD-206 S3: one tap to pick up where you left off — answered
                  in-chat by the platform_resume_context tool. Hidden during the
                  onboarding opener: a brand-new workspace has nothing to resume. */}
              {!isOnboardingOpener && (
              <motion.div
                className="mb-6 flex justify-center"
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.5, delay: 0.1 }}
              >
                <button
                  type="button"
                  onClick={() => handleSendMessage('Where did we leave off?')}
                  className="rounded-full border border-border bg-muted/40 px-4 py-1.5 text-sm text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                >
                  Where did we leave off?
                </button>
              </motion.div>
              )}

              <div ref={composer.slot} className="w-full max-w-3xl md:max-w-4xl" />
            </div>
          )}

          {/* Messages */}
          {!showWelcomeCard && (
            <div
              {...scroller}
              role="log"
              aria-live="polite"
              aria-relevant="additions"
              aria-busy={isTyping}
              aria-label="Chat messages"
              className="relative z-10 flex-1 overflow-y-scroll overscroll-contain"
            >
              {/* min-h-full + justify-end: a young thread grows upward from
                  the composer (no lone bubble stranded at the top of an
                  empty viewport); once content overflows, normal scroll. */}
              <div className="mx-auto flex min-h-full min-w-0 max-w-4xl flex-col justify-end gap-4 px-4 py-4 md:gap-6 md:px-8">

                {/* Messages */}
                {messages.map((message, index) => (
                  <Message
                    key={message.id}
                    chatId={activeChatId}
                    message={message}
                    isLoading={isTyping && index === messages.length - 1}
                    setMessages={setMessages}
                    regenerate={message.id === regenerableId ? reload : undefined}
                    onArtifactSelect={handleArtifactSelect}
                    onLaunchAsMission={handleLaunchPlanAsMission}
                    onCodeSelect={openCode}
                    onDocumentSelect={openDocument}
                    onDatabaseSelect={openDatabaseResult}
                  />
                ))}

                {/* Typing indicator removed: we show "Thinking…" on the streaming message */}

                {/* PRD-125 Phase 1: Mission suggestion card */}
                {missionSuggestion && !activePlanningMissionId && (
                  <motion.div
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.3 }}
                  >
                    <MissionSuggestionCard
                      goal={missionSuggestion.goal}
                      complexity={missionSuggestion.complexity}
                      agentId={missionSuggestion.agentId}
                      chatId={activeChatId}
                      recentMessages={messages.slice(-5).map(m => { const textPart = m.parts?.find(p => p.type === 'text'); return { role: m.role, content: textPart && 'text' in textPart ? textPart.text : '' } })}
                    />
                  </motion.div>
                )}

                {/* PRD-82A: Inline mission card after creation */}
                {activePlanningMissionId && (
                  <motion.div
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.3 }}
                  >
                    <MissionCreatedCard missionId={activePlanningMissionId} />
                  </motion.div>
                )}
              </div>
            </div>
          )}

          <ScrollToLatest shown={!atLatest && hasSentMessage} onClick={goToLatest} />

          {/* Input Area */}
          {!showWelcomeCard && (
            <div className="sticky bottom-0 z-10 bg-transparent backdrop-blur-none supports-[backdrop-filter]:bg-transparent border-0">
              <div ref={composer.slot} className="mx-auto max-w-4xl px-4 py-4 md:px-8" />
            </div>
          )}
        </div>
      )}
      {/* Plan → Mission modal: fetched for the first plan, then kept. The wrapper holds only "could not be loaded". */}
      {planMissionContent && (
        <div className="fixed inset-x-4 bottom-4 z-50 mx-auto max-w-sm empty:hidden">
          <CreateMissionModal
            key={planMissionContent.launch}
            open={planMissionModalOpen}
            onOpenChange={setPlanMissionModalOpen}
            initialGoal={planMissionContent.goal}
            initialDescription={planMissionContent.description}
          />
        </div>
      )}
    </>
  )
}
