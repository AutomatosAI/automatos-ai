'use client'

/**
 * The chat composer: the default chat's input, and Mission Mode's (components/chatbot/chat.tsx). PRD-264 EUAI-11a:
 * the page's AI label beside it is the host's (components/ai-label/ai-label.tsx), and no theme can hide it, so nothing
 * here ever waits on it; the voice button (composer-voice.tsx) has its own caption and spoken notice.
 */
import { useState, useRef, useEffect, type ChangeEvent, type RefObject } from 'react'
import { Textarea } from '@/components/ui/textarea'
import { useWordsForAuto } from '@/lib/chat/words-for-auto'
import { useKeptChatDraft } from '@/lib/enterprise/kept-chat-draft'
import { useChatSessionStore } from '@/stores/chat-session-store'
import type { VisibilityType, AppUsage } from '@/types'

import { ComposerActions } from './composer-actions'
import { ModeChips } from './composer-mode-chips'
import type { ChatModes } from './composer-modes'
import { AttachmentPicker, AttachmentStrip, type ComposerAttachment, useComposerAttachments } from './composer-attachments'

/** The box grows with its text up to this height (its max-h-[200px] class), then scrolls. */
const MAX_TEXTAREA_HEIGHT_PX = 200

/** Large input box with everything inside - Incredible-style centered card. */
const BOX_CLASS = [
  'relative w-full rounded-3xl border-2',
  'border-primary/20 focus-within:border-primary/40 focus-within:ring-2 focus-within:ring-primary/15',
  'transition-all',
].join(' ')

export interface MultimodalInputProps {
  chatId: string
  status: any
  stop: () => void
  sendMessage: (message: any) => void
  setMessages?: React.Dispatch<React.SetStateAction<any[]>>
  selectedAgentId?: number | null
  onAgentChange?: (agentId: number | null) => void
  selectedVisibilityType: VisibilityType
  usage?: AppUsage
  // PRD-40: Tool icon click handler
  onToolIconClick?: (appName: string) => void
  /** PRD-315 5.2: Live, Code, Plan and Mission, in the "+" menu; those that are on show as chips above the box. */
  modes?: ChatModes
}

/**
 * The message Send hands the chat. PRD-127: the attachments go as attachment_ids (not document:// URLs), and as file
 * parts for display (the filename chips in the message history).
 */
function composerMessage(text: string, attachments: ComposerAttachment[]) {
  return {
    role: 'user',
    content: text,
    attachment_ids: attachments.map((att) => att.attachment_id),
    parts: [
      ...attachments.map((att) => ({
        type: 'file',
        filename: att.filename,
        mediaType: att.media_type === 'image' ? 'image/*' : 'application/octet-stream',
        attachment_id: att.attachment_id,
      })),
      { type: 'text', text },
    ],
  }
}

/** The box grows with what is typed, and takes the focus back once a reply has finished streaming. */
function useTextareaFit(textareaRef: RefObject<HTMLTextAreaElement>, value: string, status: unknown): void {
  useEffect(() => {
    const textarea = textareaRef.current
    if (!textarea) return
    textarea.style.height = 'auto'
    textarea.style.height = `${Math.min(textarea.scrollHeight, MAX_TEXTAREA_HEIGHT_PX)}px`
  }, [textareaRef, value])

  // Refocus textarea when streaming finishes
  useEffect(() => {
    if (status !== 'streaming') {
      textareaRef.current?.focus()
    }
  }, [textareaRef, status])
}

export function MultimodalInput({
  chatId,
  status,
  stop,
  sendMessage,
  selectedAgentId,
  onAgentChange,
  usage,
  onToolIconClick,
  modes,
}: MultimodalInputProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  // PRD-127: ephemeral attachments
  const attachments = useComposerAttachments()
  const [input, setInput] = useState('')
  // PRD-277 US-502: enterprise keeps the unsent text across a sign-in (does nothing elsewhere).
  useKeptChatDraft(input, setInput)
  // What someone typed on the PDLC page for Auto: here to read again and send.
  useWordsForAuto(input, setInput)

  // Safe input with default
  const safeInput = input || ''
  useTextareaFit(textareaRef, safeInput, status)

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    const trimmedInput = safeInput.trim()
    if (!trimmedInput || status === 'streaming') return

    sendMessage(composerMessage(trimmedInput, attachments.uploaded))

    // Clear input and attachments
    setInput('')
    attachments.clear()

    // Reset height and refocus
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
      textareaRef.current.focus()
    }
  }

  // PRD-237: words in a new chat (no id yet) make it the person's draft, so a late cold start never replaces it.
  const handleChange = (e: ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value)
    if (!chatId && e.target.value) useChatSessionStore.getState().draftStarted()
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSubmit(e)
    }
  }

  const isStreaming = status === 'streaming'

  return (
    <form onSubmit={handleSubmit} className="w-full">
      {/* PRD-127: Ephemeral attachment upload, and the uploaded attachments */}
      <AttachmentPicker attachments={attachments} />
      <AttachmentStrip attachments={attachments} />
      <ModeChips modes={modes} onTurnedOff={() => textareaRef.current?.focus()} />

      <div className={BOX_CLASS}>
        <Textarea
          ref={textareaRef}
          value={safeInput}
          onChange={handleChange}
          onKeyDown={handleKeyDown}
          placeholder="Send a message..."
          className="min-h-[60px] max-h-[200px] w-full resize-none rounded-3xl bg-transparent border-0 px-4 pt-4 pb-14 [@media(pointer:coarse)]:pb-16 text-base text-foreground placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-0 focus-visible:ring-offset-0"
          rows={1}
        />

        {/* Bottom toolbar - inside the input */}
        <ComposerActions
          isStreaming={isStreaming}
          uploading={attachments.uploadQueue.length > 0}
          onAttach={() => attachments.fileInputRef.current?.click()}
          modes={modes}
          selectedAgentId={selectedAgentId}
          onAgentChange={onAgentChange}
          onToolIconClick={onToolIconClick}
          canSend={Boolean(safeInput.trim())}
          stop={stop}
        />
      </div>

      {/* Usage Info */}
      {usage && usage.totalTokens && (
        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <span>Tokens: {usage.totalTokens.toLocaleString()}</span>
          {usage.cost && <span>Cost: ${usage.cost.toFixed(4)}</span>}
        </div>
      )}

    </form>
  )
}
