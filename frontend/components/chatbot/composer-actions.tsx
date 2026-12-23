'use client'

/**
 * The chat composer's action row, inside the bottom of the box (multimodal-input.tsx). PRD-315 5.2: four controls and
 * no more. On the left the "+" menu (composer-menu.tsx: attach files, and the modes) and the agent picker
 * (agent-selector.tsx: pinned agents, and the picked agent's tools), on the right the voice button (composer-voice.tsx:
 * hold to talk, the quick ask) and Send, or Stop while a reply streams.
 *
 * PRD-264 EUAI-11a: the page's AI label beside the composer is the host's, and no theme can hide it, so no control here
 * waits on it. The voice button's own caption and the spoken notice say Auto is an AI too.
 */
import { Send, StopCircle } from 'lucide-react'

import { Button } from '@/components/ui/button'

import { AgentSelector } from './agent-selector'
import { ComposerMenu } from './composer-menu'
import type { ChatModes } from './composer-modes'
import { ComposerVoice } from './composer-voice'

export interface ComposerActionsProps {
  readonly isStreaming: boolean
  /** Files are uploading: attaching more waits for them. */
  readonly uploading: boolean
  /** Opens the file picker. */
  readonly onAttach: () => void
  /** Live, Code, Plan and Mission, for the "+" menu. */
  readonly modes?: ChatModes
  readonly selectedAgentId?: number | null
  readonly onAgentChange?: (agentId: number | null) => void
  readonly onToolIconClick?: (appName: string) => void
  /** Something is typed, so Send can send. */
  readonly canSend: boolean
  readonly stop: () => void
}

interface SendOrStopProps {
  readonly isStreaming: boolean
  readonly canSend: boolean
  readonly stop: () => void
}

/** Send (the form's submit), or Stop while a reply streams. */
function SendOrStop({ isStreaming, canSend, stop }: SendOrStopProps) {
  if (isStreaming) {
    return (
      <Button
        type="button"
        aria-label="Stop generating"
        onClick={stop}
        size="icon"
        className="bg-destructive hover:bg-destructive/80 h-9 w-9 rounded-xl shadow-sm"
      >
        <StopCircle aria-hidden="true" className="w-4 h-4" />
      </Button>
    )
  }
  return (
    <Button
      type="submit"
      aria-label="Send message"
      disabled={!canSend}
      size="icon"
      className="h-10 w-10 rounded-2xl disabled:opacity-50 bg-primary hover:bg-primary/90 transition-colors"
    >
      <Send aria-hidden="true" className="w-4 h-4" />
    </Button>
  )
}

/** The composer's bottom toolbar, inside the box. */
export function ComposerActions({
  isStreaming,
  uploading,
  onAttach,
  modes,
  selectedAgentId,
  onAgentChange,
  onToolIconClick,
  canSend,
  stop,
}: ComposerActionsProps) {
  return (
    <div className="flex items-center justify-between px-3 py-2 border-t border-transparent absolute bottom-0 left-0 right-0">
      <div className="flex min-w-0 items-center gap-2">
        <ComposerMenu onAttach={onAttach} attachDisabled={isStreaming || uploading} modes={modes} />

        {/* PRD: Unified Agent-Chat System — the Agent Selector is the real
            routing control. PRD-180 S3 (F035): the placebo model picker
            fallback was removed (the backend never read the chosen model —
            a control that does nothing corrodes trust in the real ones). */}
        {onAgentChange && (
          <AgentSelector selectedAgentId={selectedAgentId} onAgentChange={onAgentChange} onToolIconClick={onToolIconClick} />
        )}
      </div>

      <div className="flex shrink-0 items-center gap-3 ml-auto mr-2 mt-1">
        <ComposerVoice />
        <SendOrStop isStreaming={isStreaming} canSend={canSend} stop={stop} />
      </div>
    </div>
  )
}
