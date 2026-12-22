'use client'

/**
 * PRD-306 (D3) — interview cards in a room: any member who may post answers one, and the first submit locks it for
 * everyone. The answers go on as that person's message, answering the card's message; the agent that asked is mentioned,
 * and so runs, only when the person may run agents (`agents:execute`) and the agent can still answer here.
 */
import { useMemo } from 'react'
import type { RoomInterviews } from '@/components/rooms/room-message'
import { FORMER_MEMBER } from '@/lib/rooms/constants'
import type { RoomMessageView } from '@/lib/rooms/message-view'
import type { MentionRef, Room, RoomCandidate } from '@/lib/rooms/types'
import type { RoomSendHandle } from './use-room-send'

const YOU = 'You'
const PERSON = /^user:(\d+)$/

export interface RoomInterviewsInput {
  readonly room: Room | undefined
  readonly me: number | null
  /** The members who can be mentioned (lib/rooms/members.ts). */
  readonly members: readonly RoomCandidate[]
  readonly send: Pick<RoomSendHandle, 'send'>
  readonly canPost: boolean
  readonly canMentionAgents: boolean
  readonly reloadLatest: () => Promise<void>
}

/** The agent that asked, as a mention; none when the person may not run it or it can't answer. */
function askerOf(view: RoomMessageView, members: readonly RoomCandidate[], canMentionAgents: boolean): readonly MentionRef[] {
  const asker = canMentionAgents && view.authorType === 'agent'
    ? members.find((member) => member.type === 'agent' && member.id === view.authorId)
    : undefined
  return asker ? [{ type: 'agent', id: asker.id }] : []
}

export function useRoomInterviews(input: RoomInterviewsInput): RoomInterviews {
  const { room, me, members, canPost, canMentionAgents, reloadLatest } = input
  const { send } = input.send   // sends nothing, and says so, while another message is going out
  const people = room?.members
  return useMemo(() => ({
    nameOf: (answeredBy) => {
      const id = Number(PERSON.exec(answeredBy)?.[1])
      if (me !== null && id === me) return YOU
      return people?.find((member) => member.type === 'user' && member.id === id)?.name || FORMER_MEMBER
    },
    onStale: () => void reloadLatest(),
    ...(canPost ? {
      send: async (view: RoomMessageView, followUp: string) => {
        const result = await send({ text: followUp, mentions: askerOf(view, members, canMentionAgents), replyTo: view.id })
        return result.sent
      },
    } : {}),
  }), [people, me, members, send, canPost, canMentionAgents, reloadLatest])
}
