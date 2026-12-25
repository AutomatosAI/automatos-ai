'use client'

/**
 * One conversation in Auto's floating panel (widget-chat-tab.tsx): Auto's label, the messages and the box to write in.
 */
import { useEffect, useRef, useState } from 'react'
import { Loader2, Send, X } from 'lucide-react'

import { WidgetAiLabelFrame } from '@/components/ai-label/widget-ai-label' // PRD-264 EUAI-11a
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { useSystemRole } from '@/contexts/role-context'
import { useRefreshAgentsOnTurnEnd } from '@/hooks/use-refresh-history-on-turn-end'
import { useChat } from '@/lib/chat/hooks'
import { getPageEntry } from '@/lib/generated/page-manifest'
import { usePageContext } from '@/lib/page-context'
import type { ChatMessage } from '@/types'

import { ChatStatusAnnouncer } from './chat-status-announcer'
import { WidgetEmptyState } from './widget-empty-state'
import { WidgetMessage } from './widget-message'

export function WidgetConversation({
  chatId,
  initialMessages,
  initialAwaitingReply = false,
  pageLabel,
  onChatIdAssigned,
}: {
  /** null: a new chat, until its first reply names it. The conversation stays mounted through it. */
  chatId: string | null
  initialMessages: ChatMessage[]
  /** PRD-237 S7: the server is still producing a reply for this chat. */
  initialAwaitingReply?: boolean
  pageLabel: string
  onChatIdAssigned: (chatId: string) => void
}) {
  const scrollRef = useRef<HTMLDivElement>(null)
  const [inputValue, setInputValue] = useState('')

  // PRD-221 S5: send the structured page context (manifest key + route), not
  // the display label. The label stays UI-only.
  const pageContext = usePageContext()

  // PRD-221 S7: the current page's quick-prompt chips (from the manifest
  // mirror), with admin-only prompts hidden for non-admins. The tool layer
  // remains the real enforcer — this is a UX filter only.
  const { isAdmin } = useSystemRole()
  const quickPrompts = (getPageEntry(pageContext.page)?.quick_prompts ?? []).filter(
    (qp) => !qp.admin_only || isAdmin,
  )

  const { messages, isLoading, status, sendMessage, stop } = useChat({
    // Empty id → the backend creates the chat and streams its id back.
    id: chatId ?? '',
    initialMessages,
    initialAwaitingReply,
    selectedAgentId: undefined, // Routes to Auto (default agent)
    pageContext,
    onChatIdUpdate: onChatIdAssigned,
  })
  useRefreshAgentsOnTurnEnd(status)

  // Auto-scroll on new messages
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight
    }
  }, [messages])

  const handleSend = () => {
    const text = inputValue.trim()
    if (!text || isLoading) return
    sendMessage(text)
    setInputValue('')
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  return (
    <WidgetAiLabelFrame>
      <ChatStatusAnnouncer isBusy={isLoading} />
      {/* Messages area */}
      <div
        ref={scrollRef}
        role="log"
        aria-live="polite"
        aria-relevant="additions"
        aria-busy={isLoading}
        aria-label="Auto chat messages"
        className="flex-1 overflow-y-auto px-3 py-2 space-y-3"
      >
        {messages.length === 0 && (
          <WidgetEmptyState
            pageLabel={pageLabel}
            quickPrompts={quickPrompts}
            isLoading={isLoading}
            onSend={sendMessage}
          />
        )}

        {messages.map((msg) => (
          <WidgetMessage key={msg.id} message={msg} />
        ))}

        {isLoading && messages[messages.length - 1]?.role === 'user' && (
          <div className="flex justify-start">
            <div className="bg-secondary/40 rounded-xl px-3 py-2">
              <Loader2 className="w-4 h-4 animate-spin text-muted-foreground" aria-hidden="true" />
            </div>
          </div>
        )}
      </div>

      {/* Input area */}
      <div className="px-3 pb-3 pt-1">
        <div className="flex items-center gap-2">
          <Input
            value={inputValue}
            onChange={(e) => setInputValue(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask Auto anything..."
            disabled={isLoading}
            className="flex-1 text-sm h-9 bg-secondary/30 border-border/50"
          />
          {isLoading ? (
            <Button aria-label="Stop generating"
              size="sm"
              variant="ghost"
              onClick={stop}
              className="h-9 w-9 p-0 shrink-0"
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </Button>
          ) : (
            <Button aria-label="Send message"
              size="sm"
              onClick={handleSend}
              disabled={!inputValue.trim()}
              className="h-9 w-9 p-0 shrink-0 bg-primary/80 hover:bg-primary"
            >
              <Send className="w-4 h-4" aria-hidden="true" />
            </Button>
          )}
        </div>
      </div>
    </WidgetAiLabelFrame>
  )
}
