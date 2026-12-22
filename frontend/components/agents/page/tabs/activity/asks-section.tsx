'use client'

/**
 * PRD-291 §4.3 (D17) — Asks: what this agent asked other agents and what they asked it, read-only, from the rooms the
 * person is a member of (PRD-289 US-205; the read carries no ask text). Each row names the other agent (a link to its
 * page), whether this agent asked or was asked, the room (a link to it), the time and the state in words. Drawn only
 * where rooms are switched on (the tab decides).
 */
import type { ReactNode } from 'react'
import Link from 'next/link'

import { agentHref } from '@/lib/agents/agent-address'
import { formatRelative } from '@/lib/format-relative'
import { roomHref } from '@/lib/rooms/links'
import type { AgentAsk } from '@/lib/rooms/types'
import { ASKS_CAPTION, ASKS_EMPTY, ASKS_FAILED, ASKS_HEADING, IN_ROOM, NO_VALUE } from './activity-copy'
import { askDirectionWord, askStateWord, asksOf } from './asks-model'
import { ActivitySection, EmptyLine, SectionFailed, SectionLoading, ShowMore } from './section-parts'
import { useAgentAsks } from './use-agent-asks'

const LINK = 'underline-offset-4 hover:underline'

function AskRow({ ask }: { ask: AgentAsk }) {
  return (
    <li className="flex flex-wrap items-center gap-x-3.5 gap-y-1 border-t border-border px-4 py-3 first:border-t-0" data-testid="ask-row">
      <time dateTime={ask.createdAt ?? undefined} className="w-[84px] shrink-0 font-mono text-xs text-muted-foreground">
        {ask.createdAt ? formatRelative(ask.createdAt) : NO_VALUE}
      </time>
      <span className="min-w-0 flex-1 text-sm text-foreground">
        {askDirectionWord(ask.direction)}{' '}
        <Link href={agentHref(ask.other.id)} className={`font-medium ${LINK}`}>{ask.other.name}</Link>{' '}
        <span className="text-muted-foreground">{IN_ROOM}</span>{' '}
        <Link href={roomHref(ask.room.id)} className={LINK}>{ask.room.title}</Link>
      </span>
      <span className="text-xs text-muted-foreground" data-testid="ask-state">{askStateWord(ask.state)}</span>
    </li>
  )
}

export function AsksSection({ agentId }: { agentId: number }) {
  const { data, error, isLoading, refetch, hasNextPage, fetchNextPage, isFetchingNextPage } = useAgentAsks(agentId)
  const asks = asksOf(data?.pages ?? [])

  let body: ReactNode
  if (error) body = <SectionFailed message={ASKS_FAILED} error={error} onRetry={() => void refetch()} />
  else if (isLoading || !data) body = <SectionLoading />
  else if (asks.length === 0) body = <EmptyLine>{ASKS_EMPTY}</EmptyLine>
  else body = (
    <>
      <ol className="m-0 list-none overflow-hidden rounded-lg border border-border bg-card p-0">
        {asks.map((ask) => <AskRow key={ask.id} ask={ask} />)}
      </ol>
      {hasNextPage && <ShowMore onClick={() => void fetchNextPage()} busy={isFetchingNextPage} />}
    </>
  )

  return (
    <ActivitySection id="asks" heading={ASKS_HEADING} caption={ASKS_CAPTION}>
      {body}
    </ActivitySection>
  )
}
