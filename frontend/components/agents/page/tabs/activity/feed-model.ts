/**
 * PRD-291 §4.3 (US-104, D13) — Recent activity's rows, from the run feed filtered by agent
 * (`GET /api/activity/feed?agent_id=`). Each row opens its item through the same link builder as the
 * Command Center's feed (`feedItemHref`) and names a ticket by its number and its board status, as it does.
 * A chat row (US-306) reads "Chat", shows the chat's title and opens the chat (`chatHref`, `/chat?chatId=`).
 */
import type { ActivityFeedItem } from '@/hooks/use-activity-api'
import { boardStatusWord } from '@/components/activity/board-status-word'
import { numberedTitle } from '@/components/activity/board/ticket-kind'
import { agentHref } from '@/lib/agents/agent-address'
import { feedItemHref } from '@/lib/ticket-links'
import { FEED_STATUS_LABELS, FEED_TYPE_LABELS } from './activity-copy'

/** Rows asked for per page; "Show more" asks for the next page. */
export const FEED_PAGE_SIZE = 20
/** The feed's window: the last 30 days (the feed also takes 1d, 7d and 90d). */
export const FEED_PERIOD = '30d'

const SUCCESS_DOT = 'bg-[hsl(var(--success))]'
const FAILED_DOT = 'bg-destructive'
const RUNNING_DOT = 'bg-[hsl(var(--info))]'
const WAITING_DOT = 'bg-[hsl(var(--warning))]'
const QUIET_DOT = 'bg-muted-foreground'

const STATUS_DOTS: Readonly<Record<string, string>> = Object.freeze({
  completed: SUCCESS_DOT,
  failed: FAILED_DOT,
  running: RUNNING_DOT,
  pending: WAITING_DOT,
  paused: WAITING_DOT,
  cancelled: QUIET_DOT,
})

/** "Chat", "Routine", "Playbook" (never "recipe"), "Task"; an unknown type shows as it came. */
export function feedTypeLabel(type: string): string {
  return FEED_TYPE_LABELS[type] ?? type
}

/** A ticket's stage in the board's words ("Blocked"), else the run's status in words. */
export function feedResultWord(item: Pick<ActivityFeedItem, 'status' | 'board_status'>): string {
  return boardStatusWord(item) ?? FEED_STATUS_LABELS[item.status] ?? item.status
}

/** The dot's colour token for a run's status. */
export function feedResultDot(status: string): string {
  return STATUS_DOTS[status] ?? QUIET_DOT
}

export function feedItemTitle(item: Pick<ActivityFeedItem, 'number' | 'name'>): string {
  return numberedTitle(item.number, item.name)
}

/**
 * Where a row opens, as the Command Center's feed opens it; null when it opens nothing, or when it would open
 * this very tab (a routine with no report links to its agent's Activity tab).
 */
export function feedRowHref(item: ActivityFeedItem, agentId: number): string | null {
  const href = feedItemHref(item)
  return href === agentHref(agentId, 'activity') ? null : href
}
