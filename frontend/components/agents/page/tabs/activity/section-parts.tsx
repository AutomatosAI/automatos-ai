'use client'

/**
 * PRD-291 §4.3 — the pieces every Activity section is drawn with: a heading, a strip of numbers, one plain
 * empty line, a failed read with Retry (logged, and saying nothing of the cause), and Show more.
 */
import { useEffect, type ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { SECTION_HEADING } from '@/components/shared/page/page-parts'
import { LOADING, RETRY, SHOW_MORE } from './activity-copy'

export function ActivitySection({ id, heading, caption, children }: {
  id: string
  heading: string
  caption?: string
  children: ReactNode
}) {
  const headingId = `agent-activity-${id}`
  return (
    <section aria-labelledby={headingId} data-testid={`activity-section-${id}`} className="flex min-w-0 flex-col gap-3">
      <h2 id={headingId} className={SECTION_HEADING}>{heading}</h2>
      {caption && <p className={`text-xs text-muted-foreground ${READABLE_CLASS}`} data-testid="activity-caption">{caption}</p>}
      {children}
    </section>
  )
}

export interface Stat {
  readonly label: string
  readonly value: string
  readonly tone?: string
}

/**
 * The smallest a number's cell is, in rem: a two-line label such as "Total tokens used" still reads. The cell's
 * `basis-[8rem]` class below is the same size, written out for Tailwind.
 */
const STAT_CELL_MIN_REM = 8
/**
 * PRD-291 §4.9a (US-405): a group's cells fill the group and wrap from the group's own width, never the window's.
 * Each cell may shrink (`min-w-0`) and its label and value wrap inside it, so neither can overflow the cell. The
 * cells' left and top rules are pulled 1px under the box's edge (`-ml-px -mt-px` inside `overflow-hidden`), so only
 * the rules between cells show, however the cells wrap.
 */
const STAT_CELLS_CLASS = 'm-0 -ml-px -mt-px flex flex-wrap'
const STAT_CELL_CLASS = 'min-w-0 grow basis-[8rem] border-l border-t border-border px-4 py-3.5'

/** A group of labelled numbers in one box; the numbers fill the box and wrap when it is narrow. */
export function StatGrid({ stats, label }: { stats: readonly Stat[]; label?: string }) {
  return (
    <div className="flex min-w-0 flex-col gap-1.5" data-testid="stat-group">
      {label && <div className="text-xs text-muted-foreground">{label}</div>}
      <div className="overflow-hidden rounded-lg border border-border bg-card">
        <dl className={STAT_CELLS_CLASS} data-testid="stat-cells">
          {stats.map((stat) => (
            <div key={stat.label} className={STAT_CELL_CLASS} data-testid="stat-cell">
              <dt className="break-words text-xs text-muted-foreground">{stat.label}</dt>
              <dd className={`mt-1 break-words font-mono text-lg font-medium ${stat.tone ?? 'text-foreground'}`}>{stat.value}</dd>
            </div>
          ))}
        </dl>
      </div>
    </div>
  )
}

export interface StatGroup {
  readonly id: string
  /** Drawn above the group's box; the first group is headed by its section's heading. */
  readonly label?: string
  readonly stats: readonly Stat[]
}

/**
 * Several groups of numbers in one row that wraps from its own width (flex-wrap, no viewport breakpoint). A group
 * grows in proportion to its count of numbers from a basis of that many cells, so on a wide tab the groups share
 * one row and each number has about the same room; on a narrower one a group wraps to a row of its own. The boxes
 * line up at their foot, so a group with a label sits level with one without.
 */
export function StatRow({ groups }: { groups: readonly StatGroup[] }) {
  return (
    <div className="flex flex-wrap items-end gap-3" data-testid="activity-numbers">
      {groups.map((group) => (
        <div key={group.id} className="flex min-w-0 flex-col" data-testid={`stat-row-${group.id}`}
          style={{ flexGrow: group.stats.length, flexShrink: 1, flexBasis: `${group.stats.length * STAT_CELL_MIN_REM}rem` }}>
          <StatGrid stats={group.stats} label={group.label} />
        </div>
      ))}
    </div>
  )
}

export function SectionLoading() {
  return <p role="status" className="text-sm text-muted-foreground">{LOADING}</p>
}

export function EmptyLine({ children }: { children: ReactNode }) {
  return <p className="rounded-lg border border-dashed border-border px-4 py-6 text-center text-sm text-muted-foreground">{children}</p>
}

/** A read that failed: logged for the console, and a plain sentence with Retry for the person. */
export function SectionFailed({ message, error, onRetry }: { message: string; error: unknown; onRetry: () => void }) {
  useEffect(() => {
    console.error(`[agent activity] ${message}`, error)
  }, [message, error])
  return (
    <div role="alert" className="flex flex-wrap items-center gap-3 rounded-lg border border-border bg-card px-4 py-3 text-sm">
      <span className="flex-1 text-foreground">{message}</span>
      <Button type="button" size="sm" variant="outline" onClick={onRetry}>{RETRY}</Button>
    </div>
  )
}

export function ShowMore({ onClick, busy = false }: { onClick: () => void; busy?: boolean }) {
  return (
    <Button type="button" variant="ghost" size="sm" className="self-start" disabled={busy} onClick={onClick}>
      {busy ? LOADING : SHOW_MORE}
    </Button>
  )
}

/** A coloured dot beside a word; the word always shows, so colour is never the only sign. */
export function Dot({ tone }: { tone: string }) {
  return <span aria-hidden className={`inline-block h-[7px] w-[7px] shrink-0 rounded-full ${tone}`} />
}
