'use client'

/**
 * PRD-291 US-307 (§4.11, D24) — Replies in rooms: what this agent said in the rooms the person is a member of,
 * read-only, newest first (PRD-289 D15). Each row is the time, the room (a link to it) and the start of the reply's
 * text. Drawn only where rooms are switched on (the tab decides); built from the pieces every Activity section shares.
 */
import { useState, type ReactNode } from 'react'
import Link from 'next/link'
import { ChevronDown } from 'lucide-react'

import { MessageBody } from '@/components/rooms/room-message'
import { formatRelative } from '@/lib/format-relative'
import type { AgentReply } from '@/lib/rooms/api'
import { roomHref } from '@/lib/rooms/links'
import { NO_VALUE } from './activity-copy'
import {
  REPLIES_CAPTION, REPLIES_EMPTY, REPLIES_FAILED, REPLIES_HEADING, REPLY_COLLAPSE, REPLY_EXPAND,
} from './replies-copy'
import { hasExpandableReply, repliesOf, replyExcerpt, replyMessageView } from './replies-model'
import { ActivitySection, EmptyLine, SectionFailed, SectionLoading, ShowMore } from './section-parts'
import { useAgentReplies } from './use-agent-replies'

const LINK = 'underline-offset-4 hover:underline'
const TOGGLE_CLASS = 'inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'

function ReplyRow({ reply }: { reply: AgentReply }) {
  const [expanded, setExpanded] = useState(false)
  const excerpt = replyExcerpt(reply)
  const bodyId = `reply-body-${reply.id}`
  const canExpand = hasExpandableReply(reply)
  const chevronClass = expanded ? 'h-3.5 w-3.5 rotate-180 transition-transform' : 'h-3.5 w-3.5 transition-transform'

  return (
    <li className="flex flex-wrap items-baseline gap-x-3.5 gap-y-1 border-t border-border px-4 py-3 first:border-t-0" data-testid="reply-row">
      <time dateTime={reply.createdAt ?? undefined} className="w-[84px] shrink-0 font-mono text-xs text-muted-foreground">
        {reply.createdAt ? formatRelative(reply.createdAt) : NO_VALUE}
      </time>
      <div className="flex min-w-0 flex-1 flex-col gap-1">
        <div className="flex items-center justify-between gap-2">
          <Link href={roomHref(reply.room.id)} className={`text-sm font-medium text-foreground ${LINK}`}>{reply.room.title}</Link>
          {canExpand && (
            <button
              type="button"
              aria-expanded={expanded}
              aria-controls={expanded ? bodyId : undefined}
              onClick={() => setExpanded((open) => !open)}
              className={TOGGLE_CLASS}
            >
              {expanded ? REPLY_COLLAPSE : REPLY_EXPAND}
              <ChevronDown aria-hidden className={chevronClass} />
            </button>
          )}
        </div>
        {!expanded && excerpt && (
          <span className="break-words text-sm text-muted-foreground" data-testid="reply-excerpt">{excerpt}</span>
        )}
        {expanded && (
          <div id={bodyId} className="min-w-0 pt-1" data-testid="reply-expanded-body">
            <MessageBody view={replyMessageView(reply)} />
          </div>
        )}
      </div>
    </li>
  )
}

export function RepliesSection({ agentId }: { agentId: number }) {
  const { data, error, isLoading, refetch, hasNextPage, fetchNextPage, isFetchingNextPage } = useAgentReplies(agentId)
  const replies = repliesOf(data?.pages ?? [])

  let body: ReactNode
  if (error) body = <SectionFailed message={REPLIES_FAILED} error={error} onRetry={() => void refetch()} />
  else if (isLoading || !data) body = <SectionLoading />
  else if (replies.length === 0) body = <EmptyLine>{REPLIES_EMPTY}</EmptyLine>
  else body = (
    <>
      <ol className="m-0 list-none overflow-hidden rounded-lg border border-border bg-card p-0">
        {replies.map((reply) => <ReplyRow key={reply.id} reply={reply} />)}
      </ol>
      {hasNextPage && <ShowMore onClick={() => void fetchNextPage()} busy={isFetchingNextPage} />}
    </>
  )

  return (
    <ActivitySection id="replies" heading={REPLIES_HEADING} caption={REPLIES_CAPTION}>
      {body}
    </ActivitySection>
  )
}
