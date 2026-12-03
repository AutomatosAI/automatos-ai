/**
 * PRD-290 §4.3 — the General tab's pure parts: tags as a list, the facts as words, the agent id the Details
 * popup showed and copied, the share request it sent, and a room's address.
 */
import type { SubmitToMarketplaceRequest } from '@/hooks/use-marketplace-api'
import { AGENT_CATEGORIES } from '@/lib/agent-constants'
import { ROOM_PARAM, ROOMS_HREF } from '@/lib/rooms/constants'
import type { PageAgent } from '../../agent-page-types'
import { DEFAULT_SHARE_ICON, NOT_SET, SHARE_ICONS } from './general-copy'

/** What separates tags typed in one go (the popup took a comma-separated line). */
const TAG_SEPARATOR = /[,\n]/

const FACT_DATE: Intl.DateTimeFormatOptions = { day: 'numeric', month: 'short', year: 'numeric' }

export type AgentCategory = (typeof AGENT_CATEGORIES)[number]

/** The category with this id, or undefined for an id the list does not have. */
export function categoryById(id: string): AgentCategory | undefined {
  return AGENT_CATEGORIES.find((category) => category.id === id)
}

/** The category's name for reading, or the id itself when the list does not have it. */
export function categoryName(id: string): string {
  return categoryById(id)?.name ?? (id || NOT_SET)
}

/**
 * `tags` with what the person typed added: split on commas, trimmed, blanks dropped, and a tag already there
 * (in any case) not added twice. A new list; `tags` is not changed.
 */
export function addTags(tags: readonly string[], typed: string): string[] {
  const seen = new Set(tags.map((tag) => tag.toLowerCase()))
  const added: string[] = []
  typed.split(TAG_SEPARATOR).map((part) => part.trim()).filter(Boolean).forEach((tag) => {
    if (seen.has(tag.toLowerCase())) return
    seen.add(tag.toLowerCase())
    added.push(tag)
  })
  return [...tags, ...added]
}

/** `tags` without the one at `index`. A new list. */
export function removeTagAt(tags: readonly string[], index: number): string[] {
  return tags.filter((_, at) => at !== index)
}

/** Whether a key typed in the tag box adds what is typed so far. */
export function addsTag(key: string): boolean {
  return key === 'Enter' || key === ','
}

/** The stored type as words: `code_architect` reads "Code architect"; none reads "—". */
export function agentTypeWord(agentType: string): string {
  const words = agentType.replace(/_/g, ' ').trim()
  return words ? `${words.charAt(0).toUpperCase()}${words.slice(1)}` : NOT_SET
}

/** A date for the facts ("12 Mar 2026"); none, or one that does not parse, reads "—". */
export function factDate(value: string | null, locale?: string): string {
  if (!value) return NOT_SET
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? NOT_SET : date.toLocaleDateString(locale, FACT_DATE)
}

/** The id the Details popup showed: the public id when the agent has one, else `#<number>`. */
export function shownAgentId(agent: Pick<PageAgent, 'id' | 'public_id'>): string {
  return agent.public_id ?? `#${agent.id}`
}

/** The id the Details popup copied: the public id when the agent has one, else the number. */
export function copiedAgentId(agent: Pick<PageAgent, 'id' | 'public_id'>): string {
  return agent.public_id ?? String(agent.id)
}

/**
 * The share request, as the Details popup sent it to `POST /api/marketplace/submit`, with one change: the
 * category is the agent's saved category (as the create wizard's tick sent it), not its stored type. The
 * server clones the stored agent, so nothing unsaved rides along.
 */
export function shareRequest(agent: Pick<PageAgent, 'id' | 'agent_type'>, savedCategory: string): SubmitToMarketplaceRequest {
  return {
    item_type: 'agent',
    category: savedCategory || agent.agent_type,
    metadata: { agent_id: agent.id, icon: SHARE_ICONS[agent.agent_type] ?? DEFAULT_SHARE_ICON },
  }
}

/** A room's address on the Rooms page (`/rooms?room=<id>`), as the Rooms page links its rooms. */
export function roomHref(roomId: string): string {
  return `${ROOMS_HREF}?${ROOM_PARAM}=${encodeURIComponent(roomId)}`
}
