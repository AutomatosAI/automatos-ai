'use client'

/**
 * PRD-289 Wave 1 (US-108, D4, D11) — the room's composer: text only. `@` offers the room's members (agents only to
 * someone who may run them); picking one writes the name and records the member, and the mentions sent are the ones
 * still in the text. Enter sends, Shift+Enter starts a new line; in the `@` list the arrows move, Enter or Tab picks,
 * Escape closes. While a reply is being written, Stop asks the server to cancel it; it is shown disabled until the saved message's id is known. A send that fails puts the draft
 * back and shows the backend's sentence.
 */
import { forwardRef, useImperativeHandle, useMemo, useRef, type KeyboardEvent } from 'react'
import { Reply, Send, Square, X } from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/textarea'
import { useMentionDraft, type MentionDraftHandle } from '@/hooks/use-mention-draft'
import type { SendResult } from '@/hooks/use-room-send'
import { MESSAGE_TEXT_MAX } from '@/lib/rooms/constants'
import { mentionsToSend, presentMentions } from '@/lib/rooms/mentions'
import type { MentionRef, PostRoomMessageInput, RoomCandidate } from '@/lib/rooms/types'
import { cn } from '@/lib/utils'
import { MENTION_LIST_ID, MentionList, mentionOptionId } from './mention-list'

export const COMPOSER_LABEL = 'Message the room'
export const COMPOSER_PLACEHOLDER = 'Write a message. Type @ to mention someone.'
export const SILENT_MESSAGE_HINT = 'No agent mentioned — only people will see this message.'
export const QUICK_MENTION_MAX = 5

export interface ReplyTarget {
  readonly id: string
  readonly authorName: string
  readonly preview: string
}

export interface RoomComposerHandle {
  readonly focus: () => void
  readonly addMention: (member: RoomCandidate) => void
}

export interface RoomComposerProps {
  readonly members: readonly RoomCandidate[]
  readonly allowAgents: boolean
  readonly self: MentionRef | null
  readonly sending: boolean
  /** The id of the message being answered is known, so Stop can name it. */
  readonly canStop: boolean
  readonly replyTarget?: ReplyTarget | null
  readonly onCancelReply?: () => void
  readonly onRestoreReply?: (target: ReplyTarget) => void
  readonly onSend: (input: PostRoomMessageInput) => Promise<SendResult>
  readonly onStop: () => Promise<string | null>
}

/** True when the key was handled by the open `@` list. */
function listKey(event: KeyboardEvent<HTMLTextAreaElement>, mention: MentionDraftHandle, choose: () => void): boolean {
  if (mention.options.length === 0) return false
  switch (event.key) {
    case 'ArrowDown':
      mention.move(1)
      return true
    case 'ArrowUp':
      mention.move(-1)
      return true
    case 'Enter':
    case 'Tab':
      choose()
      return true
    case 'Escape':
      mention.close()
      return true
    default:
      return false
  }
}

function ReplyBanner({ target, onDismiss }: { readonly target: ReplyTarget; readonly onDismiss?: () => void }) {
  return (
    <div
      className="flex items-center justify-between gap-2 rounded-lg bg-muted/60 px-2.5 py-1.5 text-xs text-muted-foreground"
      data-testid="room-reply-banner"
    >
      <div className="flex min-w-0 items-center gap-1.5">
        <Reply aria-hidden className="h-3.5 w-3.5 shrink-0" />
        <span className="truncate">
          Replying to {target.authorName}
          {target.preview ? `: ${target.preview}` : ''}
        </span>
      </div>
      {onDismiss && (
        <button
          type="button"
          aria-label="Dismiss reply"
          onClick={onDismiss}
          className="flex h-5 w-5 shrink-0 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <X aria-hidden className="h-3.5 w-3.5" />
        </button>
      )}
    </div>
  )
}

function QuickMentionPills({
  agents,
  activeIds,
  onSelect,
}: {
  readonly agents: readonly RoomCandidate[]
  readonly activeIds: ReadonlySet<number>
  readonly onSelect: (agent: RoomCandidate) => void
}) {
  return (
    <div
      className="flex flex-wrap items-center gap-1.5"
      role="group"
      aria-label="Quick mention agents"
      data-testid="room-quick-mentions"
    >
      {agents.map((agent) => {
        const mentioned = activeIds.has(agent.id)
        return (
          <button
            key={agent.id}
            type="button"
            aria-pressed={mentioned}
            onClick={() => onSelect(agent)}
            className={cn(
              'rounded-full px-2.5 py-0.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
              mentioned
                ? 'bg-agent/15 text-agent'
                : 'bg-muted/70 text-muted-foreground hover:bg-muted hover:text-foreground',
            )}
          >
            @{agent.name}
          </button>
        )
      })}
    </div>
  )
}

export const RoomComposer = forwardRef<RoomComposerHandle, RoomComposerProps>(function RoomComposer(
  { members, allowAgents, self, sending, canStop, replyTarget = null, onCancelReply, onRestoreReply, onSend, onStop },
  ref,
) {
  const box = useRef<HTMLTextAreaElement>(null)
  const mention = useMentionDraft({ members, agents: allowAgents, self })
  const latest = useRef(mention.draft)
  latest.current = mention.draft
  const latestReply = useRef(replyTarget)
  latestReply.current = replyTarget
  const listOpen = mention.options.length > 0

  const eligibleAgents = useMemo(
    () => (allowAgents ? members.filter((member) => member.type === 'agent') : []),
    [allowAgents, members],
  )
  const activeAgentIds = useMemo(
    () => new Set(presentMentions(mention.draft).filter((token) => token.type === 'agent').map((token) => token.id)),
    [mention.draft],
  )
  const showQuickMentions = allowAgents && eligibleAgents.length > 0 && eligibleAgents.length <= QUICK_MENTION_MAX
  const showSilentHint = allowAgents && eligibleAgents.length > 0 && activeAgentIds.size === 0

  const placeCaret = (caret: number | null) => {
    if (caret === null) return
    requestAnimationFrame(() => {
      box.current?.focus()
      box.current?.setSelectionRange(caret, caret)
    })
  }

  const attachMention = (member: RoomCandidate) => {
    const caret = mention.addMention(member)
    box.current?.focus()
    placeCaret(caret)
  }

  useImperativeHandle(ref, () => ({
    focus: () => box.current?.focus(),
    addMention: attachMention,
  }))

  const choose = (member?: RoomCandidate) => {
    const picked = member ?? mention.options[mention.active]
    if (picked) placeCaret(mention.pick(picked))
  }

  const submit = async () => {
    const held = mention.draft
    const heldReply = replyTarget
    const text = held.text.trim()
    if (!text || sending) return
    mention.replace({ text: '', mentions: [] })
    if (heldReply) onCancelReply?.()
    const payload: PostRoomMessageInput = heldReply
      ? { text, mentions: mentionsToSend(held), replyTo: heldReply.id }
      : { text, mentions: mentionsToSend(held) }
    const result = await onSend(payload)
    // A refused message comes back to the box, unless something new was typed there meanwhile.
    if (!result.sent && !latest.current.text.trim()) {
      mention.replace(held)
      if (heldReply && !latestReply.current) onRestoreReply?.(heldReply)
    }
    if (result.error) toast.error(result.error)
  }

  const stop = async () => {
    const refused = await onStop()
    if (refused) toast.error(refused)
  }

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.nativeEvent.isComposing) return
    if (listKey(event, mention, () => choose())) {
      event.preventDefault()
      return
    }
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void submit()
    }
  }

  return (
    <form
      className="relative flex flex-col gap-2 border-t border-border bg-background p-3"
      onSubmit={(event) => {
        event.preventDefault()
        void submit()
      }}
    >
      <MentionList options={mention.options} active={mention.active} onPick={(member) => choose(member)} />
      {replyTarget && <ReplyBanner target={replyTarget} onDismiss={onCancelReply} />}
      {showQuickMentions && (
        <QuickMentionPills agents={eligibleAgents} activeIds={activeAgentIds} onSelect={attachMention} />
      )}
      <div className="flex items-end gap-2">
        <Textarea
          ref={box}
          aria-label={COMPOSER_LABEL}
          placeholder={COMPOSER_PLACEHOLDER}
          value={mention.draft.text}
          rows={2}
          maxLength={MESSAGE_TEXT_MAX}
          className="max-h-48 min-h-[44px] flex-1 resize-none"
          role="combobox"
          aria-autocomplete="list"
          aria-expanded={listOpen}
          aria-controls={listOpen ? MENTION_LIST_ID : undefined}
          aria-activedescendant={listOpen ? mentionOptionId(mention.active) : undefined}
          onChange={(event) => mention.edit(event.target.value, event.target.selectionStart ?? event.target.value.length)}
          onKeyDown={onKeyDown}
          onBlur={mention.close}
        />
        {sending ? (
          <Button type="button" variant="outline" size="icon" aria-label="Stop the reply" disabled={!canStop} onClick={() => void stop()}>
            <Square aria-hidden className="h-4 w-4" />
          </Button>
        ) : (
          <Button type="submit" size="icon" aria-label="Send" disabled={!mention.draft.text.trim()}>
            <Send aria-hidden className="h-4 w-4" />
          </Button>
        )}
      </div>
      {showSilentHint && (
        <p className="text-xs text-muted-foreground" data-testid="room-silent-hint">
          {SILENT_MESSAGE_HINT}
        </p>
      )}
    </form>
  )
})
