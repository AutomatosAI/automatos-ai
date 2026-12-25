'use client'

/**
 * PRD-306 — the interview Auto asked under a reply in a personal chat, lined up with the message's bubble in Studio; a
 * theme's ReplyExtras passes its own class and its own way to send. In Studio the answers go to the chat's composer, which
 * sends them as the person's own message (./reply-chip-event.ts), as a tapped reply chip goes.
 */
import { GrillMeCard } from '@/components/chatbot/grill-me-card'
import type { SendFollowUp } from '@/hooks/use-grill-me-card'
import type { TurnGrillMeCard } from '@/types'
import { sendReplyChip } from './reply-chip-event'

/** The avatar's width and gap (w-8 + space-x-3), so the card lines up with the message's bubble. */
const ALIGNED_CLASS = 'max-w-[92%] space-y-2 pl-11'
/** A personal chat has one person in it. */
const nameOf = () => 'You'

export interface ThreadGrillMeProps {
  readonly card: TurnGrillMeCard
  readonly chatId: string
  /** The page has nowhere to send the answers (a theme's ReplyExtras without `onReply`): only an answered card draws. */
  readonly isReadonly?: boolean
  readonly send?: SendFollowUp
  readonly className?: string
}

export function ThreadGrillMe({ card, chatId, isReadonly = false, send, className = ALIGNED_CLASS }: ThreadGrillMeProps) {
  const sendHere = send ?? ((text: string) => sendReplyChip(chatId, text))
  return <GrillMeCard card={card} nameOf={nameOf} send={isReadonly ? undefined : sendHere} className={className} />
}
