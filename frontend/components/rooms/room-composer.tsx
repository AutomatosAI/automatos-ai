'use client'

/**
 * PRD-289 Wave 1 (US-108, D4, D11) — the room's composer: text only. `@` offers the room's members (agents only to
 * someone who may run them); picking one writes the name and records the member, and the mentions sent are the ones
 * still in the text. Enter sends, Shift+Enter starts a new line; in the `@` list the arrows move, Enter or Tab picks,
 * Escape closes. While a reply is being written, Stop asks the server to cancel it; it is shown disabled until the saved message's id is known. A send that fails puts the draft
 * back and shows the backend's sentence.
 */
import { useRef, type KeyboardEvent } from 'react'
import { Send, Square } from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/textarea'
import { useMentionDraft, type MentionDraftHandle } from '@/hooks/use-mention-draft'
import type { SendResult } from '@/hooks/use-room-send'
import { MESSAGE_TEXT_MAX } from '@/lib/rooms/constants'
import { mentionsToSend } from '@/lib/rooms/mentions'
import type { MentionRef, PostRoomMessageInput, RoomCandidate } from '@/lib/rooms/types'
import { MENTION_LIST_ID, MentionList, mentionOptionId } from './mention-list'

export const COMPOSER_LABEL = 'Message the room'
export const COMPOSER_PLACEHOLDER = 'Write a message. Type @ to mention someone.'

export interface RoomComposerProps {
  readonly members: readonly RoomCandidate[]
  readonly allowAgents: boolean
  readonly self: MentionRef | null
  readonly sending: boolean
  /** The id of the message being answered is known, so Stop can name it. */
  readonly canStop: boolean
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

export function RoomComposer({ members, allowAgents, self, sending, canStop, onSend, onStop }: RoomComposerProps) {
  const box = useRef<HTMLTextAreaElement>(null)
  const mention = useMentionDraft({ members, agents: allowAgents, self })
  const latest = useRef(mention.draft)
  latest.current = mention.draft
  const listOpen = mention.options.length > 0

  const placeCaret = (caret: number | null) => {
    if (caret === null) return
    requestAnimationFrame(() => {
      box.current?.focus()
      box.current?.setSelectionRange(caret, caret)
    })
  }

  const choose = (member?: RoomCandidate) => {
    const picked = member ?? mention.options[mention.active]
    if (picked) placeCaret(mention.pick(picked))
  }

  const submit = async () => {
    const held = mention.draft
    const text = held.text.trim()
    if (!text || sending) return
    mention.replace({ text: '', mentions: [] })
    const result = await onSend({ text, mentions: mentionsToSend(held) })
    // A refused message comes back to the box, unless something new was typed there meanwhile.
    if (!result.sent && !latest.current.text.trim()) mention.replace(held)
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
      className="relative flex items-end gap-2 border-t border-border bg-background p-3"
      onSubmit={(event) => {
        event.preventDefault()
        void submit()
      }}
    >
      <MentionList options={mention.options} active={mention.active} onPick={(member) => choose(member)} />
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
    </form>
  )
}
