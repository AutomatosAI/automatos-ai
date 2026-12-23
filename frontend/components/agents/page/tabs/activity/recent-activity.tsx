'use client'

/**
 * PRD-291 §4.3 (US-104, D13) — Recent activity: the agent's routines, Playbook runs and tasks, from the run feed
 * filtered by agent (`useActivityFeed({ agentId })`, which sends `agent_id`), and (US-306, D24) the chats it
 * answered in, which a chat records from Wave 3 on (a chat from before that is not listed; rooms never are).
 * Each "Show more" adds one page, read by offset; the page count is the tab's, so it survives a move to another tab.
 */
import Link from 'next/link'

import { useActivityFeed, type ActivityFeedItem } from '@/hooks/use-activity-api'
import { formatRelative } from '@/lib/format-relative'
import { NO_VALUE, RECENT_CAPTION, RECENT_EMPTY, RECENT_FAILED, RECENT_HEADING } from './activity-copy'
import {
  FEED_PAGE_SIZE, FEED_PERIOD, feedItemTitle, feedResultDot, feedResultWord, feedRowHref, feedTypeLabel,
} from './feed-model'
import { hasMoreAfter, pageIndexes } from './paging'
import { ActivitySection, Dot, SectionFailed, SectionLoading, ShowMore } from './section-parts'

const ROW = 'flex flex-wrap items-center gap-x-3.5 gap-y-1 border-t border-border px-4 py-3 first:border-t-0'

function FeedRow({ item, agentId }: { item: ActivityFeedItem; agentId: number }) {
  const href = feedRowHref(item, agentId)
  const title = feedItemTitle(item)
  return (
    <li className={ROW} data-testid="recent-activity-row" data-type={item.type}>
      <time dateTime={item.started_at ?? undefined} className="w-[84px] shrink-0 font-mono text-xs text-muted-foreground">
        {item.started_at ? formatRelative(item.started_at) : NO_VALUE}
      </time>
      <span className="w-16 shrink-0 text-xs text-muted-foreground">{feedTypeLabel(item.type)}</span>
      <span className="min-w-0 flex-1 truncate text-sm text-foreground">
        {href ? <Link href={href} className="underline-offset-4 hover:underline">{title}</Link> : title}
      </span>
      <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
        <Dot tone={feedResultDot(item.status)} />
        {feedResultWord(item)}
      </span>
    </li>
  )
}

interface FeedPageProps {
  readonly agentId: number
  readonly index: number
  readonly isLast: boolean
  readonly onMore: () => void
}

/** One page of the feed, as list items of the section's one list. */
function FeedPage({ agentId, index, isLast, onMore }: FeedPageProps) {
  const offset = index * FEED_PAGE_SIZE
  const { data, error, isLoading, refetch } = useActivityFeed({
    agentId, limit: FEED_PAGE_SIZE, offset, period: FEED_PERIOD,
  })
  if (error) {
    return <li className={ROW}><div className="flex-1"><SectionFailed message={RECENT_FAILED} error={error} onRetry={() => void refetch()} /></div></li>
  }
  if (isLoading || !data) return <li className={ROW}><SectionLoading /></li>
  const items = data.items ?? []
  if (index === 0 && items.length === 0) {
    return <li className={`${ROW} text-sm text-muted-foreground`}>{RECENT_EMPTY}</li>
  }
  return (
    <>
      {items.map((item) => <FeedRow key={item.id} item={item} agentId={agentId} />)}
      {isLast && hasMoreAfter(offset, items.length, data.total) && (
        <li className={ROW}><ShowMore onClick={onMore} /></li>
      )}
    </>
  )
}

export function RecentActivity({ agentId, pages, onMore }: { agentId: number; pages: number; onMore: () => void }) {
  const indexes = pageIndexes(pages)
  return (
    <ActivitySection id="recent" heading={RECENT_HEADING} caption={RECENT_CAPTION}>
      <ol className="m-0 list-none overflow-hidden rounded-lg border border-border bg-card p-0">
        {indexes.map((index) => (
          <FeedPage key={index} agentId={agentId} index={index} isLast={index === indexes.length - 1} onMore={onMore} />
        ))}
      </ol>
    </ActivitySection>
  )
}
