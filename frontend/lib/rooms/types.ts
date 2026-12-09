/**
 * PRD-289 Wave 1 (US-108) — what the room routes answer (orchestrator/services/rooms/views.py and reads.py), as the
 * Rooms page reads it. Times are ISO strings with an offset (utc_iso).
 */

import type { Receipt } from '@/types'

/** A person (`user`, their users.id) or an agent (`agent`, its agents.id). */
export type MemberType = 'user' | 'agent'

/** A message's author; the backend answers null when the author is gone. */
export interface RoomAuthor {
  readonly type: MemberType
  readonly id: number
  readonly name: string
}

/** One part of a stored message: text, reasoning, narration, receipts, or the `removed` marker. */
export interface RoomMessagePart {
  readonly type: string
  readonly text?: string
  readonly reasoning?: string
  readonly narration?: string
  readonly receipts?: readonly Receipt[]
}

export interface MentionRef {
  readonly type: MemberType
  readonly id: number
}

/** PRD-289 Wave 2 (D14): where an ask between two agents stands. */
export type AskState = 'waiting' | 'answered' | 'refused' | 'timed_out'

/** The agent an ask was sent to. */
export interface AskedAgent {
  readonly type: 'agent'
  readonly id: number
  readonly name: string
}

/**
 * A message that is an ask from one agent to another (its author is the asker, its text parts the ask). `reason` is a
 * code the backend sets on a refused or timed-out ask (lib/rooms/ask-copy.ts); `replyMessageId` names the reply once
 * there is one.
 */
export interface RoomAsk {
  readonly id: string
  readonly state: AskState
  readonly reason: string | null
  readonly to: AskedAgent
  readonly waits: boolean
  readonly replyMessageId: string | null
}

export interface RoomMessage {
  readonly id: string
  readonly role: string
  readonly author: RoomAuthor | null
  readonly mentions: readonly MentionRef[]
  readonly replyTo: string | null
  readonly parts: readonly RoomMessagePart[]
  readonly createdAt: string | null
  /** Wave 2: the ask this message is, or null. Missing in older answers, and on a pending message: read as null. */
  readonly ask?: RoomAsk | null
}

export interface RoomMember {
  readonly type: MemberType
  readonly id: number
  readonly name: string
  readonly role: string
  readonly addedAt: string | null
  /** Present for agents: e.g. `'active'`, `'paused'`, `'inactive'`. */
  readonly status?: string | null
  /** Present for agents: false when inactive, paused, or running as a CLI session. */
  readonly canAnswer?: boolean
}

interface RoomBase {
  readonly id: string
  readonly title: string
  readonly roomKind: string
  /** PRD-290 §5.4: the kind as a person reads it, decided by the server (a module's kind by its own label). */
  readonly roomKindLabel?: string
  readonly createdAt: string | null
  readonly updatedAt: string | null
  /** The caller's room role; null for a workspace manager who is not a member. */
  readonly myRole: string | null
  /** PRD-289 Wave 4 (D12): the person muted the room (no push when they are mentioned); false for a non-member. */
  readonly myMuted?: boolean
  readonly memberCount: number
  readonly peopleCount: number
  readonly agentCount: number
}

/** `GET /api/rooms/{id}`. `turnInFlight` (as `GET /api/chat/{id}` has it) is optional until the turns lane lands. */
export interface Room extends RoomBase {
  readonly members: readonly RoomMember[]
  readonly turnInFlight?: boolean
}

export interface RoomLastMessage {
  readonly id: string
  readonly author: RoomAuthor | null
  readonly text: string
  readonly createdAt: string | null
}

/** One row of `GET /api/rooms`. */
export interface RoomSummary extends RoomBase {
  readonly lastMessage: RoomLastMessage | null
}

/** `GET /api/rooms/{id}/messages`: oldest first; `nextBefore` pages further back while `hasMore`. */
export interface RoomMessagesPage {
  readonly messages: readonly RoomMessage[]
  readonly hasMore: boolean
  readonly nextBefore: string | null
}

export interface RoomSearchResult {
  readonly messageId: string
  readonly roomId: string
  readonly roomTitle: string
  readonly author: RoomAuthor | null
  readonly text: string
  readonly createdAt: string | null
}

/** A new member: a person in a room role, or an agent (always `member`). */
export interface NewRoomMember {
  readonly type: MemberType
  readonly id: number
  readonly role?: string
}

/** PRD-290 §5.4 — a kind a room can be made of (`GET /api/rooms/kinds`): core's, or a module's that is on. */
export interface RoomKindOption {
  /** `channel`, `standup`, or a module's `<module id>/<name>`. */
  readonly name: string
  readonly label: string
  /** The module that brings it; null for core's own. */
  readonly module: string | null
  /** Whether Auto joins a room of the kind. */
  readonly auto: boolean
  /** How many of the module's agents the kind adds. */
  readonly agents: number
}

/** An agent a module's kind names that did not join the new room, and why. */
export interface RoomLeftOut {
  readonly name: string
  readonly reason: string
}

/** `POST /api/rooms`: the room, and the agents its kind named that were left out. */
export interface CreatedRoom extends Room {
  readonly leftOut?: readonly RoomLeftOut[]
}

export interface CreateRoomInput {
  readonly title: string
  readonly roomKind: string
  readonly members: readonly NewRoomMember[]
}

/** `POST /api/rooms/{id}/messages`: text only, and the mentions as data beside it (D4). */
export interface PostRoomMessageInput {
  readonly text: string
  readonly mentions: readonly MentionRef[]
  readonly replyTo?: string | null
}

/** One of an agent's asks, as `GET /api/rooms/asks?agent_id=` lists it (Wave 2, D14; the agent page draws it). */
export interface AgentAsk {
  readonly id: string
  /** `sent`: the agent asked; `received`: it was asked. */
  readonly direction: 'sent' | 'received'
  /** The agent on the other side of the ask. */
  readonly other: RoomAuthor
  readonly room: { readonly id: string; readonly title: string }
  readonly state: AskState
  readonly createdAt: string | null
  readonly answeredAt: string | null
}

/** `GET /api/rooms/asks?agent_id=`: one page of the agent's asks; `nextBefore` pages further back while `hasMore`. */
export interface AgentAsksPage {
  readonly asks: readonly AgentAsk[]
  readonly hasMore: boolean
  readonly nextBefore: string | null
}

/** Someone who may be added to a room or mentioned in it, as the pickers list them. */
export interface RoomCandidate {
  readonly type: MemberType
  readonly id: number
  readonly name: string
}
