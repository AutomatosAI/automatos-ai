'use client'

/**
 * Studio's Activity list as a table (activity-tab.tsx), on a desktop only. PRD-315 4.1: a day's runs of one routine
 * or Playbook are one line, which opens to show each run; its failed runs are drawn under it even while it is closed
 * (activity/run-groups.ts).
 */
import { Fragment, type MouseEvent, type ReactNode } from 'react'
import { ChevronDown, ChevronRight } from 'lucide-react'

import type { ActivityFeedItem } from '@/hooks/use-activity-api'
import { numberedTitle } from '@/components/activity/board/ticket-kind'
import { failedWords, runsUnder, runsWords, type RunGroup } from '@/components/activity/run-groups'
import { cn } from '@/lib/utils'

import type { ActivityListProps } from './activity-cards'
import { agentNameOf, fmtClock, fmtDuration, fmtRel, stageWord, statusKind, tokensOf, typeWord } from './activity-format'
import { toneFor } from './agent-tones'

const NAME_BUTTON =
  'nm block text-left rounded-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2'
/** A press on one of these, inside a row, is not a press on the row. */
const CONTROLS = 'button, a, input, select, textarea, [role="button"], [role="menuitem"]'

/** A press anywhere on the row, but not on a control in it, nor at the end of selecting its text. */
function pressOnRow(onPress: () => void) {
  return (event: MouseEvent<HTMLTableRowElement>) => {
    if ((event.target as HTMLElement).closest(CONTROLS) || window.getSelection()?.toString()) return
    onPress()
  }
}

interface RowShellProps {
  readonly item: ActivityFeedItem
  readonly className?: string
  readonly testId: string
  readonly onPress: () => void
  /** The Event cell. */
  readonly children: ReactNode
}

/** One line: when, source, event, agent, status, duration and tokens. */
function RowShell({ item, className, testId, onPress, children }: RowShellProps) {
  const agent = agentNameOf(item)
  return (
    <tr onClick={pressOnRow(onPress)} style={{ cursor: 'pointer' }} className={className} data-testid={testId}>
      <td className="mono">
        <div>{fmtClock(item.started_at)}</div>
        <div style={{ fontSize: 10, color: 'hsl(var(--muted-foreground))' }}>{fmtRel(item.started_at)} ago</div>
      </td>
      <td className="mono" style={{ color: 'hsl(var(--foreground) / 0.7)' }}>
        {typeWord(item.type)}
      </td>
      <td>{children}</td>
      <td>
        <span
          aria-hidden
          style={{ display: 'inline-block', width: 8, height: 8, borderRadius: 2, background: toneFor(agent).bg, marginRight: 8, verticalAlign: 'middle' }}
        />
        <span className="ag">{agent}</span>
      </td>
      <td>
        {/* PRD-252 R5: a ticket's stage in the board's words; PRD-292 §4.7: never the tone's code (OK, ERR) */}
        <span className={`cc-status-pill ${statusKind(item.status)}`}>● {stageWord(item).toUpperCase()}</span>
      </td>
      <td className="mono" style={{ textAlign: 'right' }}>{fmtDuration(item.duration_seconds)}</td>
      <td className="mono" style={{ textAlign: 'right' }}>{tokensOf(item)}</td>
    </tr>
  )
}

function UnderName({ children }: { children: ReactNode }) {
  return <div className="mt-0.5 font-mono text-[10.5px] text-muted-foreground">{children}</div>
}

function RunRow({ item, inGroup = false, onOpen }: { item: ActivityFeedItem; inGroup?: boolean; onOpen: (item: ActivityFeedItem) => void }) {
  return (
    <RowShell item={item} className={inGroup ? 'bg-muted/30' : undefined} testId="activity-run" onPress={() => onOpen(item)}>
      <div className={inGroup ? 'pl-5' : undefined}>
        <button type="button" onClick={() => onOpen(item)} className={NAME_BUTTON}>
          {numberedTitle(item.number, item.name)}
        </button>
        {item.summary && <UnderName>{item.summary}</UnderName>}
      </div>
    </RowShell>
  )
}

/** A day's repeats: the newest run's outcome, how many there were and how many failed. */
function GroupRow({ group, open, onToggle }: { group: RunGroup; open: boolean; onToggle: () => void }) {
  const Chevron = open ? ChevronDown : ChevronRight
  const failed = failedWords(group)
  return (
    <RowShell item={group.latest} testId="activity-group" onPress={onToggle}>
      <button type="button" onClick={onToggle} aria-expanded={open} className={cn(NAME_BUTTON, '!flex flex-wrap items-center gap-2')}>
        <span>{group.latest.name}</span>
        <Chevron className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        {failed && <span className="cc-status-pill err">{failed}</span>}
      </button>
      <UnderName>{runsWords(group)}</UnderName>
    </RowShell>
  )
}

export function ActivityTable({ entries, groups, onOpen }: ActivityListProps) {
  return (
    <table className="cc-act-table">
      <thead>
        <tr>
          <th style={{ width: 84 }}>When</th>
          <th style={{ width: 90 }}>Source</th>
          <th>Event</th>
          <th style={{ width: 140 }}>Agent</th>
          <th style={{ width: 88 }}>Status</th>
          <th style={{ width: 84, textAlign: 'right' }}>Duration</th>
          <th style={{ width: 88, textAlign: 'right' }}>Tokens</th>
        </tr>
      </thead>
      <tbody>
        {entries.map((entry) => {
          if (entry.kind === 'single') return <RunRow key={entry.key} item={entry.item} onOpen={onOpen} />
          const open = groups.isOpen(entry.key)
          return (
            <Fragment key={entry.key}>
              <GroupRow group={entry} open={open} onToggle={() => groups.toggle(entry.key)} />
              {runsUnder(entry, open).map((run) => (
                <RunRow key={run.id} item={run} inGroup onOpen={onOpen} />
              ))}
            </Fragment>
          )
        })}
      </tbody>
    </table>
  )
}
