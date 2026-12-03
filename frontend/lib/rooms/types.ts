/**
 * PRD-289 Wave 1 (US-108) — what the room routes answer (orchestrator/services/rooms/views.py and reads.py), as the
 * Rooms page reads it. Times are ISO strings with an offset (utc_iso).
 */

/** A person (`user`, their users.id) or an agent (`agent`, its agents.id). */
export type MemberType = 'user' | 'agent'

/** A message's author; the backend answers null when the author is gone. */
export interface RoomAuthor {
  readonly type: MemberType
  readonly id: number
  readonly name: string
}

/** One part of a stored message: text, or the `removed` marker an erased message keeps. */
export interface RoomMessagePart {
  readonly type: string
  readonly text?: string
}

export interface MentionRef {
  readonly type: MemberType
  readonly id: number
}

export interface RoomMessage {
  readonly id: string
  readonly role: string
  readonly author: RoomAuthor | null
  readonly mentions: readonly MentionRef[]
  readonly replyTo: string | null
  readonly parts: readonly RoomMessagePart[]
  readonly createdAt: string | null
}

export interface RoomMember {
  readonly type: MemberType
  readonly id: number
  readonly name: string
  readonly role: string
  readonly addedAt: string | null
}

interface RoomBase {
  readonly id: string
  readonly title: string
  readonly roomKind: string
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

/** Someone who may be added to a room or mentioned in it, as the pickers list them. */
export interface RoomCandidate {
  readonly type: MemberType
  readonly id: number
  readonly name: string
}
