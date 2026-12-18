/**
 * PRD-289 Wave 1 (US-108, §5.3, D4) — the composer's mention model. A mention is data, not text: picking a member from
 * the `@` list inserts `@Name` into the text AND records the member in the draft's mentions. What is sent beside the
 * text is the recorded members whose `@Name` is still in the text when it is sent, in the order they appear: removing
 * the name removes the mention, and typing `@Name` by hand records nothing.
 *
 * Pure functions over plain values; the composer (components/rooms/room-composer.tsx) holds the draft.
 */
import type { MentionRef, RoomCandidate } from './types'

/** A picked member, with the name inserted for it. */
export type MentionToken = RoomCandidate

export interface MentionDraft {
  readonly text: string
  readonly mentions: readonly MentionToken[]
}

/** The `@query` being typed before the caret: its `@` at `start`, the caret at `end`. */
export interface MentionQuery {
  readonly start: number
  readonly end: number
  readonly query: string
}

export const EMPTY_DRAFT: MentionDraft = Object.freeze({ text: '', mentions: Object.freeze([]) as readonly MentionToken[] })

/** How many members the `@` list shows at once. */
export const MENTION_LIST_MAX = 8

/** Maximum distinct mentions allowed in one message (orchestrator/api/rooms_models.py MENTIONS_IN_ONE_MESSAGE_MAX). */
export const MAX_MENTIONS_PER_MESSAGE = 50

const AT = '@'
const SPACE = /\s/
const WORD_CHAR = /[\p{L}\p{N}_]/u

function sameMember(a: MentionRef, b: MentionRef): boolean {
  return a.type === b.type && a.id === b.id
}

/** The `@query` the caret is in, or null: an `@` at the start or after a space, and no space or `@` since. */
export function mentionQueryAt(text: string, caret: number): MentionQuery | null {
  const before = text.slice(0, Math.max(0, Math.min(caret, text.length)))
  const start = before.lastIndexOf(AT)
  if (start < 0) return null
  if (start > 0 && !SPACE.test(before.charAt(start - 1))) return null
  const query = before.slice(start + 1)
  if (SPACE.test(query) || query.includes(AT)) return null
  return { start, end: before.length, query }
}

export interface CandidateFilter {
  /** Agents are offered only to someone who may run them (agents:execute). */
  readonly agents: boolean
  /** The person typing, who is not offered to themselves. */
  readonly self?: MentionRef | null
}

/** The members the `@` list offers for `query`: names starting with it first, then names holding it. */
export function mentionCandidates(
  members: readonly RoomCandidate[],
  query: string,
  filter: CandidateFilter,
): readonly RoomCandidate[] {
  const wanted = query.trim().toLowerCase()
  const offered = members.filter((member) => {
    if (member.type === 'agent' && !filter.agents) return false
    if (filter.self && sameMember(member, filter.self)) return false
    return member.name.toLowerCase().includes(wanted)
  })
  const starts = offered.filter((member) => member.name.toLowerCase().startsWith(wanted))
  const holds = offered.filter((member) => !member.name.toLowerCase().startsWith(wanted))
  return [...starts, ...holds].slice(0, MENTION_LIST_MAX)
}

export interface InsertedMention {
  readonly draft: MentionDraft
  /** Where the caret goes: after the inserted name and its space. */
  readonly caret: number
}

/** Replace the `@query` with `@Name ` and record the member (once). */
export function insertMention(draft: MentionDraft, at: MentionQuery, member: RoomCandidate): InsertedMention {
  const token = `${AT}${member.name} `
  const text = draft.text.slice(0, at.start) + token + draft.text.slice(at.end)
  const known = draft.mentions.some((mention) => sameMember(mention, member))
  const picked: MentionToken = { type: member.type, id: member.id, name: member.name }
  const mentions = known ? draft.mentions : [...draft.mentions, picked]
  return { draft: { text, mentions }, caret: at.start + token.length }
}

/** Programmatically attach `@Name ` without an open `@query`, keeping existing text and avoiding duplicates. */
export function appendMention(draft: MentionDraft, member: RoomCandidate): InsertedMention {
  const current = presentMentions(draft)
  if (current.some((mention) => sameMember(mention, member)) || current.length >= MAX_MENTIONS_PER_MESSAGE) {
    return { draft, caret: draft.text.length }
  }
  const picked: MentionToken = { type: member.type, id: member.id, name: member.name }
  const known = draft.mentions.some((mention) => sameMember(mention, member))
  const mentions = known ? draft.mentions : [...draft.mentions, picked]
  if (presentMentions({ text: draft.text, mentions }).some((mention) => sameMember(mention, member))) {
    return { draft: { text: draft.text, mentions }, caret: draft.text.length }
  }
  const separator = draft.text.length > 0 && !SPACE.test(draft.text.charAt(draft.text.length - 1)) ? ' ' : ''
  const text = `${draft.text}${separator}${AT}${member.name} `
  return { draft: { text, mentions }, caret: text.length }
}

type Range = readonly [number, number]

function isBoundary(text: string, start: number, end: number): boolean {
  const before = start === 0 ? '' : text.charAt(start - 1)
  const after = text.charAt(end)
  return (before === '' || SPACE.test(before)) && (after === '' || !WORD_CHAR.test(after))
}

function overlaps(start: number, end: number, taken: readonly Range[]): boolean {
  return taken.some(([from, to]) => start < to && end > from)
}

/** Where `@name` first stands in `text` as a whole name, outside ranges a longer name already holds; -1 if nowhere. */
function positionOf(text: string, name: string, taken: readonly Range[]): number {
  const token = `${AT}${name}`
  let from = 0
  for (;;) {
    const at = text.indexOf(token, from)
    if (at < 0) return -1
    const end = at + token.length
    if (isBoundary(text, at, end) && !overlaps(at, end, taken)) return at
    from = at + 1
  }
}

interface Placed {
  readonly token: MentionToken
  readonly at: number
}

/** The recorded members whose `@Name` is in the text, in the order they appear (a longer name wins its place). */
function placedMentions(text: string, mentions: readonly MentionToken[]): readonly Placed[] {
  const longestFirst = [...mentions].sort((a, b) => b.name.length - a.name.length)
  const placed = longestFirst.reduce<{ taken: readonly Range[]; found: readonly Placed[] }>((acc, token) => {
    if (!token.name || acc.found.some((entry) => sameMember(entry.token, token))) return acc
    const at = positionOf(text, token.name, acc.taken)
    if (at < 0) return acc
    const range: Range = [at, at + token.name.length + 1]
    return { taken: [...acc.taken, range], found: [...acc.found, { token, at }] }
  }, { taken: [], found: [] })
  return [...placed.found].sort((a, b) => a.at - b.at)
}

/** The draft's mentions that are still in its text (the composer prunes after every edit). */
export function presentMentions(draft: MentionDraft): readonly MentionToken[] {
  return placedMentions(draft.text, draft.mentions).map((entry) => entry.token)
}

/** What is sent beside the text: `[{type, id}]`, each member once, in the order they appear. */
export function mentionsToSend(draft: MentionDraft): readonly MentionRef[] {
  return presentMentions(draft).map((token) => ({ type: token.type, id: token.id }))
}
