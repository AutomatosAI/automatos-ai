'use client'

/**
 * Studio's Activity list as cards (activity-tab.tsx). PRD-315 4.1: a day's runs of one routine or Playbook are one
 * card, which opens to show each run; its failed runs are drawn under it even while it is closed
 * (activity/run-groups.ts).
 */
import { Fragment, type ReactNode } from 'react'
import { ChevronDown, ChevronRight } from 'lucide-react'

import type { ActivityFeedItem } from '@/hooks/use-activity-api'
import { boardStatusWord } from '@/components/activity/board-status-word'
import { numberedTitle } from '@/components/activity/board/ticket-kind'
import { failedWords, runTitle, runsUnder, runsWords, type FeedEntry, type RunGroup } from '@/components/activity/run-groups'
import type { OpenGroups } from '@/components/activity/use-open-groups'
import { cn } from '@/lib/utils'

import { agentNameOf, fmtClock, fmtDuration, statusKind, statusPip, tokensOf, typeWord } from './activity-format'
import { initialFor, toneFor } from './agent-tones'

/** On a phone the row is its mark and its words: the four columns left the name about 45 px. */
const PHONE_CARD = 'max-md:!grid-cols-[28px_minmax(0,1fr)] max-md:!gap-y-1.5'
/** The stylesheet drops the time below a desktop's width; on a phone it has a line of its own. */
const PHONE_TIME = 'max-md:!block max-md:col-start-2'
/** A run drawn under its group's row. */
const RUN_IN_GROUP = 'bg-muted/30 !pl-10'

interface CardShellProps {
  readonly item: ActivityFeedItem
  readonly className?: string
  readonly testId?: string
  readonly expanded?: boolean
  readonly onPress: () => void
  readonly children: ReactNode
}

/** One card: the outcome's mark, what it was, who ran it, when, how long and how many tokens. */
function CardShell({ item, className, testId, expanded, onPress, children }: CardShellProps) {
  const agent = agentNameOf(item)
  const stage = boardStatusWord(item)
  return (
    <button type="button" className={cn('cc-act-card', PHONE_CARD, className)} data-testid={testId} aria-expanded={expanded} onClick={onPress}>
      <span className={`pip ${statusKind(item.status)}`}>{statusPip(item.status)}</span>
      <div style={{ minWidth: 0, textAlign: 'left' }}>{children}</div>
      <div className="ag max-md:col-start-2">
        <span className="av" style={{ background: toneFor(agent).bg }}>
          {initialFor(agent)}
        </span>
        <span>{agent}</span>
      </div>
      <span className={cn('ts', PHONE_TIME)}>
        {fmtClock(item.started_at)} · {typeWord(item.type)}
        {stage && ` · ${stage}`}
      </span>
      <span className="dur max-md:hidden">{fmtDuration(item.duration_seconds)}</span>
      <span className="cost">{tokensOf(item)}</span>
    </button>
  )
}

function RunCard({ item, inGroup = false, onOpen }: { item: ActivityFeedItem; inGroup?: boolean; onOpen: (item: ActivityFeedItem) => void }) {
  return (
    <CardShell item={item} className={inGroup ? RUN_IN_GROUP : undefined} testId="activity-run" onPress={() => onOpen(item)}>
      <div className="nm">{inGroup ? runTitle(item) : numberedTitle(item.number, item.name)}</div>
      {item.summary && <div className="det">{item.summary}</div>}
      {item.error_message && (
        <div className="det" style={{ color: 'hsl(var(--accent))', marginTop: 2 }}>
          {item.error_message}
        </div>
      )}
    </CardShell>
  )
}

/** A day's repeats: the newest run's outcome, how many there were and how many failed. */
function GroupCard({ group, open, onToggle }: { group: RunGroup; open: boolean; onToggle: () => void }) {
  const Chevron = open ? ChevronDown : ChevronRight
  const failed = failedWords(group)
  return (
    <CardShell item={group.latest} testId="activity-group" expanded={open} onPress={onToggle}>
      <div className="nm flex flex-wrap items-center gap-x-2 gap-y-1">
        <span>{group.latest.name}</span>
        <Chevron className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        {failed && <span className="cc-status-pill err">{failed}</span>}
      </div>
      <div className="det">{runsWords(group)}</div>
    </CardShell>
  )
}

export interface ActivityListProps {
  readonly entries: readonly FeedEntry[]
  readonly groups: OpenGroups
  readonly onOpen: (item: ActivityFeedItem) => void
}

export function ActivityCards({ entries, groups, onOpen }: ActivityListProps) {
  return (
    <div className="cc-act-cards">
      {entries.map((entry) => {
        if (entry.kind === 'single') return <RunCard key={entry.key} item={entry.item} onOpen={onOpen} />
        const open = groups.isOpen(entry.key)
        return (
          <Fragment key={entry.key}>
            <GroupCard group={entry} open={open} onToggle={() => groups.toggle(entry.key)} />
            {runsUnder(entry, open).map((run) => (
              <RunCard key={run.id} item={run} inGroup onOpen={onOpen} />
            ))}
          </Fragment>
        )
      })}
    </div>
  )
}
