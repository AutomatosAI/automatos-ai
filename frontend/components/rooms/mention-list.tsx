'use client'

/**
 * PRD-289 Wave 1 (US-108, D4) — the list `@` opens in the composer: the room's members (people, and agents for someone
 * who may run them), filtered by what follows the `@` (lib/rooms/mentions.ts). The composer keeps focus in its text box
 * and drives the list with the arrow keys, Enter and Escape (aria-activedescendant); a click picks too.
 */
import { Bot, User } from 'lucide-react'
import type { RoomCandidate } from '@/lib/rooms/types'
import { cn } from '@/lib/utils'

export const MENTION_LIST_ID = 'room-mention-list'
export const MENTION_LIST_LABEL = 'Members to mention'

export function mentionOptionId(index: number): string {
  return `${MENTION_LIST_ID}-option-${index}`
}

export interface MentionListProps {
  readonly options: readonly RoomCandidate[]
  readonly active: number
  readonly onPick: (member: RoomCandidate) => void
}

export function MentionList({ options, active, onPick }: MentionListProps) {
  if (options.length === 0) return null
  return (
    <ul
      id={MENTION_LIST_ID}
      role="listbox"
      aria-label={MENTION_LIST_LABEL}
      className="absolute bottom-full left-0 z-20 mb-2 max-h-64 w-full max-w-sm overflow-y-auto rounded-xl border border-border bg-popover p-1 text-popover-foreground shadow-md"
    >
      {options.map((member, index) => (
        <li
          key={`${member.type}:${member.id}`}
          id={mentionOptionId(index)}
          role="option"
          aria-selected={index === active}
          // Keep the text box focused: the pick happens on mouse down, before a blur.
          onMouseDown={(event) => {
            event.preventDefault()
            onPick(member)
          }}
          className={cn(
            'flex cursor-pointer items-center gap-2 rounded-lg px-2 py-1.5 text-sm',
            index === active ? 'bg-accent text-accent-foreground' : 'hover:bg-muted',
          )}
        >
          {member.type === 'agent' ? (
            <Bot aria-hidden className="h-4 w-4 text-agent" />
          ) : (
            <User aria-hidden className="h-4 w-4 text-muted-foreground" />
          )}
          <span className="truncate">{member.name}</span>
          <span className="ml-auto text-xs text-muted-foreground">{member.type === 'agent' ? 'Agent' : 'Person'}</span>
        </li>
      ))}
    </ul>
  )
}
