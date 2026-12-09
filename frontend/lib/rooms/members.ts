/**
 * PRD-289 Wave 1 (US-108) — the room's members as the pickers and the composer use them: one key per member, the
 * candidates not yet in the room, and the members the `@` list offers.
 */
import type { MemberType, MentionRef, RoomCandidate, RoomMember } from './types'

/** One key per member: a person and an agent may share an id. */
export function memberKey(member: { readonly type: MemberType; readonly id: number }): string {
  return `${member.type}:${member.id}`
}

/** Read a key back; null when it is not one. */
export function parseMemberKey(key: string): MentionRef | null {
  const [type, raw] = key.split(':')
  const id = Number.parseInt(raw ?? '', 10)
  if ((type !== 'user' && type !== 'agent') || !Number.isInteger(id) || id <= 0) return null
  return { type, id }
}

/** The candidates who are not in the room yet. */
export function notInRoom(candidates: readonly RoomCandidate[], members: readonly RoomMember[]): readonly RoomCandidate[] {
  const held = new Set(members.map(memberKey))
  return candidates.filter((candidate) => !held.has(memberKey(candidate)))
}

/** Whether a room member can currently be mentioned (excludes paused, inactive, or non-answering agents). */
export function isMentionableAgent(member: RoomMember): boolean {
  if (member.type !== 'agent') return true
  if (member.canAnswer === false) return false
  if (member.status != null && member.status !== 'active') return false
  return true
}

/** The members as the `@` list offers them. */
export function mentionableMembers(members: readonly RoomMember[]): readonly RoomCandidate[] {
  return members
    .filter((member) => member.name.trim() && isMentionableAgent(member))
    .map(({ type, id, name }) => ({ type, id, name }))
}

/** Whether a member is the person signed in. */
export function isMe(member: { readonly type: MemberType; readonly id: number }, me: number | null): boolean {
  return me !== null && member.type === 'user' && member.id === me
}
