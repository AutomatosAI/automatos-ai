'use client'

/**
 * The message box and what stands above it, the same in every layout of the chat (chat.tsx: a new chat, a thread,
 * beside the canvas, beside a document): the one setup, key or credit card, the live call's strip, the suggestions of
 * a tool, then the box with its four controls (PRD-315 5.2, 5.6). All of it is in the page's flow: nothing here lies
 * over the conversation or the box.
 */
import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { MultimodalInput } from '@/components/proactive/composer-with-suggestion' // PRD-268: + the suggestion pinned above it in the Auto thread
import { ToolSuggestionBar, type ToolSuggestionBarProps } from '@/components/suggestions/ToolSuggestionBar'
import { LiveVoiceMode } from '@/components/voice/LiveVoiceMode'
import { VoiceErrorBoundary } from '@/components/voice/VoiceErrorBoundary'
import { cn } from '@/lib/utils'

import type { ChatModes } from './composer-modes'
import type { MultimodalInputProps } from './multimodal-input'

export interface ChatComposerProps extends Omit<MultimodalInputProps, 'modes'>, ChatModes {
  /** Where the page's first-run card goes (use-kept-slot.ts). */
  readonly firstRunSlot: (element: HTMLElement | null) => void
  readonly suggestions: ToolSuggestionBarProps
  /** PRD-246: on a phone the canvas waits behind the chat; this brings it back. */
  readonly onOpenCanvas?: () => void
  readonly className?: string
}

function CanvasPill({ onClick }: { readonly onClick: () => void }) {
  return (
    <div className="flex justify-end">
      <button
        type="button"
        onClick={onClick}
        className={cn('rounded-full border border-border bg-secondary px-3 py-2 text-xs font-medium text-foreground', FOCUS_RING, TOUCH_TARGET)}
      >
        Canvas
      </button>
    </div>
  )
}

export function ChatComposer({
  firstRunSlot,
  suggestions,
  onOpenCanvas,
  className,
  codeOn,
  planOn,
  missionOn,
  onCodeClick,
  onCodeOff,
  onPlanClick,
  onMissionClick,
  onMissionOff,
  ...box
}: ChatComposerProps) {
  const modes: ChatModes = { codeOn, planOn, missionOn, onCodeClick, onCodeOff, onPlanClick, onMissionClick, onMissionOff }
  return (
    <div className={className} data-testid="chat-composer">
      <div ref={firstRunSlot} />
      <div className="space-y-3">
        {onOpenCanvas && <CanvasPill onClick={onOpenCanvas} />}
        {/* PRD-207: a live call stands on the message box: one conversation, spoken or typed. */}
        <VoiceErrorBoundary>
          <LiveVoiceMode />
        </VoiceErrorBoundary>
        {/* PRD-40: Tool Suggestion Bar */}
        <ToolSuggestionBar {...suggestions} />
        <MultimodalInput {...box} modes={modes} />
      </div>
    </div>
  )
}
