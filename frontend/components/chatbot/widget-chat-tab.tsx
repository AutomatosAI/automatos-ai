'use client'

/**
 * The Auto tab of the floating panel: the same conversation session as the chat page (PRD-237), so the active chat and
 * the open tabs are the same in both. The panel is new on every page (MainLayout is per page), and the session store
 * is what makes it keep going.
 */
import { useRouter } from 'next/navigation'
import { Loader2 } from 'lucide-react'

import { useChatSessionHydration } from '@/hooks/use-chat-session'

import { ChatNotLoaded } from './chat-not-loaded'
import { useShownConversation } from './use-shown-conversation'
import { WidgetConversation } from './widget-conversation'
import { WidgetThreadSwitcher } from './widget-thread-switcher'

// The page the widget names in its greeting ("Ask me anything about …"), by MainLayout's page key.
const PAGE_LABELS: Record<string, string> = {
  dashboard: 'Dashboard',
  agents: 'Agent Management',
  documents: 'Knowledge Base',
  tools: 'Tools & Integrations',
  marketplace: 'Marketplace',
  analytics: 'Analytics',
  workspace: 'Workspace',
  activity: 'Activity',
  settings: 'Settings',
  team: 'Team Management',
  chat: 'Chat',
  looks: 'Make it yours',
}

function OpeningChat() {
  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-2 text-muted-foreground">
      <Loader2 className="w-4 h-4 animate-spin" />
      <p className="text-xs">Opening your chat…</p>
    </div>
  )
}

export function WidgetChatTab({ currentPage, onClose }: { readonly currentPage: string; readonly onClose: () => void }) {
  const router = useRouter()
  const { hydrated } = useChatSessionHydration()
  const { view, failed, retry, startNew, named } = useShownConversation({ hydrated })

  // The chat page reads the same session, so it lands on this chat.
  const openFullChat = () => {
    onClose()
    router.push('/chat')
  }

  return (
    <div className="flex flex-col h-[400px]">
      <WidgetThreadSwitcher
        hydrated={hydrated}
        shownChatId={view?.chatId ?? null}
        onNewChat={startNew}
        onOpenFullChat={openFullChat}
      />
      {view ? (
        <WidgetConversation
          key={view.key}
          chatId={view.chatId}
          initialMessages={view.messages}
          initialAwaitingReply={view.awaitingReply}
          pageLabel={PAGE_LABELS[currentPage] || currentPage}
          onChatIdAssigned={named}
        />
      ) : failed ? (
        <ChatNotLoaded onRetry={retry} />
      ) : (
        <OpeningChat />
      )}
    </div>
  )
}
