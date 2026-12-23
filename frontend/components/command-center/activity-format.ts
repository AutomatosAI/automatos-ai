/**
 * The words, marks and figures of a row in Studio's Activity list, shared by its cards (activity-cards.tsx) and its
 * table (activity-table.tsx).
 */
import { formatDistanceToNowStrict } from 'date-fns'

import type { ActivityFeedItem } from '@/hooks/use-activity-api'
import { boardStatusWord } from '@/components/activity/board-status-word'
import { FEED_STATUS_LABELS, FEED_TYPE_LABELS } from '@/components/agents/page/tabs/activity/activity-copy'

/** A figure the feed does not have. */
const NONE = '—'
/** Who a row with no agent is from. */
const NO_AGENT = 'System'

export type StatusKind = 'ok' | 'err' | 'warn' | 'info' | 'run'

/** A row's kind in words: Playbook, Routine, Chat, Mission, Task (PRD-292 §4.7). */
export function typeWord(type: string): string {
  return FEED_TYPE_LABELS[type] ?? type
}

/** A row's stage: a ticket's in the board's words (PRD-252 R5), else the feed's status in words. */
export function stageWord(item: ActivityFeedItem): string {
  return boardStatusWord(item) ?? FEED_STATUS_LABELS[item.status] ?? item.status
}

export function agentNameOf(item: ActivityFeedItem): string {
  return item.agent?.name || item.agents?.[0]?.name || NO_AGENT
}

export function statusKind(s: ActivityFeedItem['status']): StatusKind {
  switch (s) {
    case 'completed':
      return 'ok'
    case 'failed':
      return 'err'
    case 'cancelled':
      return 'warn'
    case 'paused':
    case 'pending':
      return 'info'
    case 'running':
    default:
      return 'run'
  }
}

export function statusPip(s: ActivityFeedItem['status']): string {
  switch (s) {
    case 'completed':
      return '✓'
    case 'failed':
      return '!'
    case 'cancelled':
      return '×'
    case 'paused':
      return '||'
    case 'running':
      return '↻'
    default:
      return '·'
  }
}

export function fmtClock(ts: string | null): string {
  if (!ts) return NONE
  try {
    return new Date(ts).toLocaleTimeString('en-GB', {
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return NONE
  }
}

export function fmtRel(ts: string | null): string {
  if (!ts) return NONE
  try {
    return formatDistanceToNowStrict(new Date(ts), { addSuffix: false })
  } catch {
    return NONE
  }
}

export function fmtDuration(seconds: number | null): string {
  if (seconds == null) return NONE
  if (seconds < 60) return `${Math.round(seconds)}s`
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m`
  const h = Math.floor(seconds / 3600)
  const m = Math.floor((seconds % 3600) / 60)
  return `${h}h ${m}m`
}

function fmtTokens(tokens: number | null | undefined): string {
  if (!tokens) return NONE
  if (tokens >= 1_000_000) return `${(tokens / 1_000_000).toFixed(1)}M tok`
  if (tokens >= 1_000) return `${(tokens / 1_000).toFixed(1)}k tok`
  return `${tokens} tok`
}

/** The tokens a row used: a routine's own count, or a Playbook run's total. */
export function tokensOf(item: ActivityFeedItem): string {
  return fmtTokens(item.tokens_used ?? item.total_tokens)
}
