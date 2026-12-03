'use client'

/**
 * PRD-291 §4.3 — the pieces every Activity section is drawn with: a heading, a strip of numbers, one plain
 * empty line, a failed read with Retry (logged, and saying nothing of the cause), and Show more.
 */
import { useEffect, type ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { SECTION_HEADING } from '../../tab-parts'
import { LOADING, RETRY, SHOW_MORE } from './activity-copy'

export function ActivitySection({ id, heading, caption, children }: {
  id: string
  heading: string
  caption?: string
  children: ReactNode
}) {
  const headingId = `agent-activity-${id}`
  return (
    <section aria-labelledby={headingId} data-testid={`activity-section-${id}`} className="flex flex-col gap-3">
      <h2 id={headingId} className={SECTION_HEADING}>{heading}</h2>
      {caption && <p className="text-xs text-muted-foreground">{caption}</p>}
      {children}
    </section>
  )
}

export interface Stat {
  readonly label: string
  readonly value: string
  readonly tone?: string
}

/** A row of labelled numbers in one box; two to a row on a phone. */
export function StatGrid({ stats, label }: { stats: readonly Stat[]; label?: string }) {
  return (
    <div className="flex flex-col gap-1.5">
      {label && <div className="text-xs text-muted-foreground">{label}</div>}
      <dl className="grid grid-cols-2 overflow-hidden rounded-lg border border-border bg-card sm:grid-flow-col sm:auto-cols-fr sm:grid-cols-none">
        {stats.map((stat) => (
          <div key={stat.label} className="border-l border-t border-border px-4 py-3.5 first:border-l-0 sm:border-t-0">
            <dt className="text-xs text-muted-foreground">{stat.label}</dt>
            <dd className={`mt-1 font-mono text-lg font-medium ${stat.tone ?? 'text-foreground'}`}>{stat.value}</dd>
          </div>
        ))}
      </dl>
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
