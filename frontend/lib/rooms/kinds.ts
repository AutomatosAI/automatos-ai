/**
 * PRD-290 §5.4 (US-201) — the kinds the Rooms page offers when a room is made, and what to say about the agents a
 * module's kind left out. Core's kinds are always offered, so the dialog works while the kinds are read, and when
 * they cannot be: a module's kind is offered only once the server says its module is on.
 */
import { ROOM_KIND_LABELS, ROOM_KINDS } from './constants'
import type { RoomKindOption, RoomLeftOut, RoomSummary } from './types'

/** Core's own kinds, as the server names them. */
export const CORE_KIND_OPTIONS: readonly RoomKindOption[] = ROOM_KINDS.map((name) => ({
  name,
  label: ROOM_KIND_LABELS[name],
  module: null,
  auto: false,
  agents: 0,
}))

/** The kinds to offer: the server's answer, or core's own until it comes (or when it cannot be read). */
export function kindOptions(answer: readonly RoomKindOption[] | undefined): readonly RoomKindOption[] {
  return answer && answer.length > 0 ? answer : CORE_KIND_OPTIONS
}

/**
 * A room's kind as a person reads it: the server's `roomKindLabel`; from a server that sends none, core's label, or
 * a module kind's own name (the part after `/`). Never the whole `<module id>/<name>`.
 */
export function roomKindLabel(room: Pick<RoomSummary, 'roomKind' | 'roomKindLabel'>): string {
  if (room.roomKindLabel) return room.roomKindLabel
  return ROOM_KIND_LABELS[room.roomKind] ?? room.roomKind.slice(room.roomKind.indexOf('/') + 1)
}

/** A module kind's line under the picker: who joins with it. Null for core's kinds. */
export function kindJoinsSentence(option: RoomKindOption | undefined): string | null {
  if (!option || option.module === null) return null
  const agents = option.agents === 1 ? '1 of its agents' : `${option.agents} of its agents`
  const who = option.auto ? (option.agents > 0 ? `${agents} and Auto join` : 'Auto joins') : `${agents} join`
  return `From the module ${option.module}: ${who} the room.`
}

/** What to tell the person when agents the kind names did not join; null when every one did. */
export function leftOutSentence(leftOut: readonly RoomLeftOut[] | undefined): string | null {
  if (!leftOut || leftOut.length === 0) return null
  return `Not added: ${leftOut.map((item) => `${item.name} (${item.reason})`).join('; ')}`
}
