/**
 * PRD-252 R1 — every ticket reference opens that ticket.
 *
 * The board opens its viewer for `?task_id=<id>`, fetching the ticket by id, so
 * a filtered ticket, one done long ago or a mission step opens all the same.
 * `&question=<grant id>` opens it at that question. F218: the classic activity
 * feed built `?task=<id>`, which nothing read, and Needs you linked to the whole
 * board, so a click landed on a column of tickets instead of the one that needed
 * the owner. Every surface builds its link here.
 *
 * PRD-292 §4.1: each Command Center section has its own address (`/command-center/board`, …), built by
 * lib/command-center/sections.ts; an old `?tab=` link is replaced with it.
 */
import { agentHref } from '@/lib/agents/agent-address'
import { commandCenterHref } from '@/lib/command-center/sections'
import type { ApprovalGrant } from './api-client'
import type { ActivityFeedItem } from '@/hooks/use-activity-api'

export const BOARD_HREF = commandCenterHref('board')
export const QUESTIONS_HREF = commandCenterHref('questions')

type QuestionRef = Pick<ApprovalGrant, 'id' | 'subject_type' | 'subject_id' | 'owner'>

/** The board, opened at one ticket and, when given, at one of its questions. */
export function ticketHref(taskId: string | number, questionId?: string | number | null): string {
  return commandCenterHref('board', { task_id: taskId, question: questionId })
}

/** A question known only by its id (a notification): the board finds its ticket. */
export function questionIdHref(questionId: string | number): string {
  return commandCenterHref('board', { question: questionId })
}

/** The ticket a question was asked on, or null for a question about anything else. */
export function questionTicketId(q: Omit<QuestionRef, 'id'>): string | null {
  if (q.subject_type === 'board_task' && q.subject_id) return String(q.subject_id)
  const owned = q.owner?.ticket?.id
  return owned != null ? String(owned) : null
}

/** A question opens inside its ticket; one asked about anything else opens the Questions tab. */
export function questionHref(q: QuestionRef): string {
  const ticket = questionTicketId(q)
  return ticket ? ticketHref(ticket, q.id) : QUESTIONS_HREF
}

/** A mission's own page, where its plan is approved or rejected. */
export function missionHref(missionId: string | number): string {
  return `/missions/${encodeURIComponent(String(missionId))}`
}

/** A Playbook run's page. It is read under its Playbook, so the address names both. */
export function playbookRunHref(executionId: string, playbook: string | number): string {
  return `/activity/execution?id=${encodeURIComponent(executionId)}&recipeId=${encodeURIComponent(String(playbook))}`
}

/** The Command Center's summary, where Auto's Read and the Suggested list are (PRD-268 US-W01a). */
export const SUGGESTED_HREF = commandCenterHref('summary')
/** The query parameter that scrolls the Suggested list to one card and outlines it. */
export const SUGGESTION_PARAM = 'suggestion'

/** One suggestion's card in the Suggested list: what its suggestion_ready bell row opens. */
export function suggestionHref(suggestionId: string): string {
  return commandCenterHref('summary', { [SUGGESTION_PARAM]: suggestionId })
}

/** The chat. */
export const CHAT_HREF = '/chat'

/** The Deliverables page. */
export const DELIVERABLES_HREF = '/deliverables'
/** The query parameter that opens one Deliverable on it: /deliverables?deliverable=<id> (F298, PRD-260 K8). */
export const DELIVERABLE_PARAM = 'deliverable'

/** Make it yours, Play's looks (PRD-260 K9). */
export const LOOKS_HREF = '/looks'
/** The active look's style sheet. */
export const LOOK_STYLE_HREF = '/looks/style'

/**
 * A conversation's link: a query param on /chat, so client-side auth loads the
 * thread (the /chat/[id] server route 404s without a server-side auth context).
 */
export function chatHref(chatId: string): string {
  return `${CHAT_HREF}?chatId=${encodeURIComponent(chatId)}`
}

/**
 * Where an activity row opens: the thing itself (the Activity tab, the classic
 * feed, the Activity widget and global search). Only playbooks (recipes) belong
 * in the ExecutionKitchen viewer. Routines are heartbeats: they go to the report
 * they produced, else to the agent that owns them. A chat opens only when the feed
 * gave it a link (`source_url`): the reader's own chats carry one, and a visitor
 * conversation of someone else's opens nothing.
 */
export function feedItemHref(item: ActivityFeedItem): string | null {
  const id = item.source_id
  switch (item.type) {
    case 'mission':
      return id ? missionHref(id) : null
    case 'chat':
      return id && item.source_url ? chatHref(id) : null
    case 'recipe':
      // The feed id is "recipe-<execId>"; source_id is the recipe id.
      return id ? playbookRunHref(item.id.replace(/^recipe-/, ''), id) : null
    case 'task':
      return id ? ticketHref(id) : null
    case 'routine':
      if (item.source_url?.startsWith('/deliverables/explorer')) return item.source_url
      return item.agent?.id ? agentHref(item.agent.id, 'activity') : null
    default:
      return null
  }
}
