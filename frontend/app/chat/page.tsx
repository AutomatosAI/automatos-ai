'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import { normalizeCodeRoot } from '@/components/widgets/CodingCanvasWidget/code-root'
import { useQueryClient } from '@tanstack/react-query'
import { AnimatePresence, motion } from 'framer-motion'
import { useSearchParams, useRouter } from 'next/navigation'
import { ArrowLeft, History } from 'lucide-react'
import { toast } from 'sonner'
import { MainLayout } from '@/components/layout/main-layout'
import { Chat } from '@/components/chatbot/chat'
import { ChatNotLoaded } from '@/components/chatbot/chat-not-loaded'
import { useResetAgentLink } from '@/components/chatbot/agent-link'
import { ChatTabs, type ChatTab } from '@/components/chatbot/chat-tabs'
import { AppSidebar } from '@/components/chatbot/sidebar'
import { StudioChatShell } from '@/components/chatbot/studio-chat-shell'
import { AutoNowRail } from '@/components/chatbot/auto-now-rail'
import { AutoNowPill } from '@/components/chatbot/auto-now-pill'
import { useChatMission } from '@/components/chatbot/use-chat-mission'
import { useShownConversation } from '@/components/chatbot/use-shown-conversation'
import { autoThreadQueryKey } from '@/components/proactive/use-auto-thread'
import { useAutoNowOpen } from '@/hooks/use-auto-now'
import { Sheet, SheetContent } from '@/components/ui/sheet'
import { Button } from '@/components/ui/button'
import { usePageAPI } from '@/hooks/use-page-api'
import { useIsMobile } from '@/hooks/use-mobile'
import { useIsStudio } from '@/hooks/use-studio-theme'
import { useChatSessionHydration } from '@/hooks/use-chat-session'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { useMissionStore } from '@/stores/mission-store'
import { useChatSessionStore } from '@/stores/chat-session-store'
import { getChat, getChatHistory } from '@/lib/chat/api'
import { sessionTabs } from '@/lib/chat/chat-session'
import type { Chat as ChatType, ChatMessage } from '@/types'

// Force dynamic rendering
export const dynamic = 'force-dynamic'

const DRAFT_TITLE = 'New chat'
const UNTITLED = 'Chat'
/** How many recent conversations are asked for the titles of unnamed tabs. */
const TITLE_CACHE_ROWS = 20

/** These chats' titles: from the recent history, then one by one. A chat that cannot be read keeps the label 'Chat'. */
async function titlesOf(chatIds: string[]): Promise<Record<string, string>> {
  const recent = await getChatHistory(TITLE_CACHE_ROWS).catch(() => [])
  const known = new Map(recent.map((row) => [row.id, row.title]))
  const pairs = await Promise.all(
    chatIds.map(async (id) => {
      const title = known.get(id) ?? (await getChat(id).catch(() => null))?.title
      return title ? [[id, title] as const] : []
    }),
  )
  return Object.fromEntries(pairs.flat())
}

function tellChatIsGone() {
  toast.error('That chat is no longer available')
}

function withoutParam(params: URLSearchParams | null, name: string): string {
  const next = new URLSearchParams(params?.toString() ?? '')
  next.delete(name)
  const query = next.toString()
  return query ? `/chat?${query}` : '/chat'
}

export default function ChatPage() {
  usePageAPI('chat')
  const isMobile = useIsMobile()
  // PRD-244 (two styles, two tones): the Studio style renders the three-column
  // shell on desktop; the Classic style keeps its own chat layout. Both fork at
  // the shared 1024 px breakpoint; below it the classic layout serves both
  // styles until the mobile pass (PRD-245).
  const isStudio = useIsStudio()
  const searchParams = useSearchParams()
  const router = useRouter()
  const setPlanMode = useMissionStore((s) => s.setPlanMode)

  // US-015: Deep-link params — ?mode=plan&from=assignments
  const modeParam = searchParams?.get('mode') ?? null
  const fromParam = searchParams?.get('from') ?? null
  // Deep-link: /chat?chatId=<id> opens that conversation as a tab (Activity links).
  const chatIdParam = searchParams?.get('chatId') ?? null
  // PRD-235 W2: /chat?repo=<folder> opens Code mode on that folder (a ticket's session or a repo under projects/).
  const repoParam = normalizeCodeRoot(searchParams?.get('repo')) ?? undefined
  const ticketParam = (searchParams?.get('ticket') || '').replace(/[^0-9]/g, '') || undefined
  // PRD-239 S7 v2: /chat?ticket=…&runtime=1 opens the Runtime Canvas (explorer + the session's terminal)
  const runtimeParam = searchParams?.get('runtime') === '1'

  // Activate plan mode when arriving via ?mode=plan
  useEffect(() => {
    if (modeParam === 'plan') {
      setPlanMode(true)
    }
  }, [modeParam, setPlanMode])

  // PRD-237: the conversation session — which chat is on screen and which are
  // open as tabs — persists per workspace+user and is shared with the widget.
  const { hydrated } = useChatSessionHydration()
  const session = useChatSessionStore((s) => s.session)
  const openChat = useChatSessionStore((s) => s.openChat)
  const newDraft = useChatSessionStore((s) => s.newDraft)
  const closeTab = useChatSessionStore((s) => s.closeTab)
  const closeDraft = useChatSessionStore((s) => s.closeDraft)
  const setTitles = useChatSessionStore((s) => s.setTitles)
  const resetAgentLink = useResetAgentLink()

  // The message box asks whether the chat is Auto's own thread: the chat read here answers it.
  const queryClient = useQueryClient()
  const rememberChat = useCallback(
    (chat: ChatType) => {
      if (chat.kind !== undefined) queryClient.setQueryData(autoThreadQueryKey(chat.id), chat)
    },
    [queryClient],
  )
  const { view, failed, retry, startNew, open, named, reset } = useShownConversation({
    hydrated,
    onLoaded: rememberChat,
    onGone: tellChatIsGone,
  })
  useChatMission(view)
  const [isHistoryOpen, setIsHistoryOpen] = useState(false)
  // PRD-244 D5: the "Auto now" aside of the Classic layout (the Studio shell
  // carries the same rail); persisted per browser, off on phones.
  const [autoNowOpen, setAutoNowOpen] = useAutoNowOpen('classicChatAutoNowOpen')
  const coldStartRef = useRef(false)
  const deepLinkRef = useRef<string | null>(null)
  const workspaceId = useWorkspaceOptional()?.workspace?.id
  const prevWorkspaceIdRef = useRef<string | undefined>(workspaceId)

  // Clear active conversation view and cold-start flag immediately on workspace switch
  // so Workspace A's mounted <Chat> cannot send requests against Workspace B.
  useEffect(() => {
    if (prevWorkspaceIdRef.current && workspaceId && prevWorkspaceIdRef.current !== workspaceId) {
      coldStartRef.current = false
      reset()
    }
    prevWorkspaceIdRef.current = workspaceId
  }, [workspaceId, reset])

  // Classic and Studio are two trees, so a change of style draws the chat anew: read it again, or it would come back
  // with only the messages it was opened with.
  const drawnInStudioRef = useRef(isStudio)
  useEffect(() => {
    if (drawnInStudioRef.current === isStudio) return
    drawnInStudioRef.current = isStudio
    reset()
  }, [isStudio, reset])

  // A deep link wins over the stored pointer, once per value. The param is then
  // dropped from the URL so New Chat + reload does not re-open it.
  useEffect(() => {
    if (!hydrated || !chatIdParam || deepLinkRef.current === chatIdParam) return
    deepLinkRef.current = chatIdParam
    openChat(chatIdParam)
    router.replace(withoutParam(searchParams, 'chatId'))
  }, [hydrated, chatIdParam, openChat, router, searchParams])

  // Cold start on this device (nothing stored, no deep link): land on the most
  // recent conversation — "stay on the last chat" — else start a draft.
  useEffect(() => {
    if (!hydrated || chatIdParam || coldStartRef.current) return
    if (session.openChatIds.length > 0 || session.draftOpen) return
    coldStartRef.current = true
    let cancelled = false
    getChatHistory(1)
      .then((rows) => {
        if (cancelled) return
        if (rows[0]) openChat(rows[0].id)
        else newDraft()
      })
      .catch(() => {
        if (!cancelled) newDraft()
      })
    return () => {
      cancelled = true
    }
  }, [hydrated, chatIdParam, session.openChatIds.length, session.draftOpen, openChat, newDraft])

  // Tab labels: fill any open tab that has none stored. The chat on screen names its own.
  const unnamedKey = session.openChatIds.filter((id) => !session.titles[id] && id !== session.activeChatId).join(',')
  useEffect(() => {
    if (!hydrated || !unnamedKey) return
    let cancelled = false
    void titlesOf(unnamedKey.split(',')).then((titles) => {
      if (!cancelled) setTitles(titles)
    })
    return () => {
      cancelled = true
    }
  }, [hydrated, unnamedKey, setTitles])

  // Handle selecting a chat from the history panel (messages already fetched).
  const handleChatSelect = useCallback(
    (chat: ChatType, messages: ChatMessage[]) => {
      rememberChat(chat)
      open(chat, messages)
      setIsHistoryOpen(false)
    },
    [rememberChat, open],
  )

  // New Chat: a draft tab — the backend names the conversation on the first message.
  const handleNewChat = useCallback(() => {
    startNew()
    resetAgentLink()
    setIsHistoryOpen(false)
  }, [startNew, resetAgentLink])

  const tabs: ChatTab[] = sessionTabs(session).map((tab) => ({
    id: tab.id,
    isDraft: tab.isDraft,
    title: tab.isDraft ? DRAFT_TITLE : session.titles[tab.id as string] ?? UNTITLED,
    active: tab.isDraft ? session.activeChatId === null : session.activeChatId === tab.id,
    unread: tab.isDraft ? false : session.unreadChatIds.includes(tab.id as string),
  }))

  const handleTabSelect = (tab: ChatTab) => {
    if (tab.isDraft) {
      if (session.activeChatId !== null) newDraft()
      return
    }
    openChat(tab.id as string)
  }

  const handleTabClose = (tab: ChatTab) => {
    if (tab.isDraft) closeDraft()
    else closeTab(tab.id as string)
  }

  // Toggle chat history from main Automatos sidebar (chat-only menu item)
  useEffect(() => {
    const handler = () => setIsHistoryOpen((v) => !v)
    window.addEventListener('automatos:chat-history-toggle', handler as any)
    return () => window.removeEventListener('automatos:chat-history-toggle', handler as any)
  }, [])

  const loadingChat = (
    <div className="flex h-full items-center justify-center" role="status" aria-label="Loading chat">
      <div className="h-6 w-6 animate-spin rounded-full border-2 border-primary border-t-transparent" />
    </div>
  )
  const conversation = view ? (
    <Chat
      key={view.key}
      id={view.chatId ?? ''}
      onChatIdAssigned={named}
      initialMessages={view.messages}
      initialVisibilityType={view.chat?.visibility || 'private'}
      autoResume={false}
      initialLastContext={view.chat?.lastContext}
      initialAwaitingReply={view.awaitingReply}
      initialCodeRoot={repoParam}
      initialCodeTicket={ticketParam}
      initialCodeRuntime={runtimeParam}
    />
  ) : failed ? (
    <ChatNotLoaded onRetry={retry} />
  ) : (
    loadingChat
  )

  const historyPanel = (
    <AppSidebar
      onChatSelect={handleChatSelect}
      onNewChat={handleNewChat}
      activeChatId={session.activeChatId}
      onChatClosed={closeTab}
    />
  )

  // The way back to Assignments when a ticket opened this chat — shown in
  // both layouts (it lived only in the classic one).
  const backToAssignments = fromParam === 'assignments' && (
    <div className="absolute top-2 left-3 z-30">
      <Button
        variant="ghost"
        size="sm"
        className="gap-1.5 text-muted-foreground hover:text-foreground"
        onClick={() => router.push('/assignments')}
      >
        <ArrowLeft className="h-4 w-4" />
        Assignments
      </Button>
    </div>
  )

  // Studio desktop: the three-column ledger layout
  if (isStudio) {
    return (
      <MainLayout fullBleed>
        <StudioChatShell
          selectedChatId={session.activeChatId ?? ''}
          selectedChat={view?.chat ?? null}
          onSelectChat={handleChatSelect}
          onNewChat={handleNewChat}
          openChatIds={session.openChatIds}
          unreadChatIds={session.unreadChatIds}
          titles={session.titles}
          onCloseTab={closeTab}
        >
          <div className="sh-chat-body">
            {backToAssignments}
            {conversation}
          </div>
        </StudioChatShell>
      </MainLayout>
    )
  }

  // Classic layout (the Classic style on desktop, every style below 1024 px)
  return (
    <MainLayout>
      <div className="relative flex h-[calc(100dvh-5rem)] flex-col md:h-[calc(100vh-8rem)]">
        {isMobile ? (
          <div className="flex shrink-0 items-center gap-1 border-b border-border/40 px-2">
            <Button
              type="button"
              variant="ghost"
              size="sm"
              onClick={() => setIsHistoryOpen((open) => !open)}
              aria-expanded={isHistoryOpen}
              className="h-8 shrink-0 gap-1.5 px-2 text-xs text-muted-foreground hover:text-foreground"
            >
              <History className="h-4 w-4" />
              <span>History</span>
            </Button>
            <div className="min-w-0 flex-1 [&>[role=tablist]]:border-b-0 [&>[role=tablist]]:px-0">
              <ChatTabs tabs={tabs} onSelect={handleTabSelect} onClose={handleTabClose} onNew={handleNewChat} />
            </div>
          </div>
        ) : (
          <ChatTabs tabs={tabs} onSelect={handleTabSelect} onClose={handleTabClose} onNew={handleNewChat} />
        )}
        <div className="relative min-h-0 flex-1">
          {backToAssignments}
          {isMobile ? (
            <Sheet open={isHistoryOpen} onOpenChange={setIsHistoryOpen}>
              <SheetContent side="left" className="w-[300px] p-0 bg-background/95 backdrop-blur-lg safe-bottom">
                {historyPanel}
              </SheetContent>
            </Sheet>
          ) : (
            <AnimatePresence>
              {isHistoryOpen && (
                <motion.aside
                  initial={{ x: -24, opacity: 0 }}
                  animate={{ x: 0, opacity: 1 }}
                  exit={{ x: -24, opacity: 0 }}
                  transition={{ type: 'spring', stiffness: 320, damping: 30 }}
                  className="absolute left-0 top-0 z-20 h-full w-[320px]"
                >
                  <div className="h-full rounded-r-3xl border-r border-warning/20 bg-background/35 backdrop-blur-xl shadow-[0_0_80px_rgba(0,0,0,0.55)]">
                    {historyPanel}
                  </div>
                </motion.aside>
              )}
            </AnimatePresence>
          )}

          {!isMobile && (
            <>
              <div className="absolute top-2 right-3 z-30">
                <AutoNowPill
                  open={autoNowOpen}
                  onToggle={() => setAutoNowOpen(!autoNowOpen)}
                  className="rounded-full border border-border bg-background/70 px-2.5 py-1 text-[11px] text-muted-foreground backdrop-blur hover:text-foreground"
                />
              </div>
              <AnimatePresence>
                {autoNowOpen && (
                  <motion.aside
                    initial={{ x: 24, opacity: 0 }}
                    animate={{ x: 0, opacity: 1 }}
                    exit={{ x: 24, opacity: 0 }}
                    transition={{ type: 'spring', stiffness: 320, damping: 30 }}
                    className="absolute right-0 top-0 z-20 h-full w-[320px]"
                    aria-label="Auto now rail"
                  >
                    <div className="h-full overflow-y-auto rounded-l-3xl border-l border-warning/20 bg-background/35 p-4 pt-12 backdrop-blur-xl shadow-[0_0_80px_rgba(0,0,0,0.55)]">
                      <AutoNowRail />
                    </div>
                  </motion.aside>
                )}
              </AnimatePresence>
            </>
          )}

          <div className="h-full">{conversation}</div>
        </div>
      </div>
    </MainLayout>
  )
}
