'use client'

/**
 * PRD-300 §5.13 (US-216) — "How this is made", opened from a tile's menu, in the app's own sheet. It reads like a
 * label on a tin: the tile's label; Source; Asks for (the server's `describe.asks`); Shows (`describe.shows`);
 * Refreshes; for a list with status colours, which words are marked and as what, and that the marks are part of the
 * dashboard (D22); Who can see it; Made by; and the line, always there, that the figure comes straight from its source
 * and no AI model reads it. It is drawn from what it is given (the component's label and kind, its feed's state, the
 * dashboard's record) and calls nothing.
 */
import { Shield } from 'lucide-react'

import { Sheet, SheetContent, SheetDescription, SheetTitle } from '@/components/ui/sheet'
import type { DashboardComponentName } from '@/lib/a2ui/limits'
import {
  HOW_MADE_NOTE,
  HOW_THIS_IS_MADE,
  PART_WORDS,
  SHEET_ASKS_FOR,
  SHEET_MADE_BY,
  SHEET_REFRESHES,
  SHEET_SHOWS,
  SHEET_SOURCE,
  SHEET_TONES,
  SHEET_WHO,
  tonesLine,
} from '@/lib/dashboards/labels'
import type { ToneEntry } from '@/lib/dashboards/status-tones'
import type { DashboardRecord, FeedState } from '@/lib/dashboards/types'

import { madeLines, promiseLine, refreshLines, whoLines } from './how-made-lines'
import { sourceWhat } from './source-line'

export interface HowMadeSheetProps {
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
  /** The tile's label and kind. */
  readonly label: string
  readonly kind: DashboardComponentName
  /** Its feed's state, or undefined while it has none. */
  readonly feed: FeedState | undefined
  readonly dashboard: DashboardRecord
  /** A list's status colours; none for any other tile. */
  readonly tones?: readonly ToneEntry[]
}

function Line({ term, lines, mono = false }: { term: string; lines: readonly string[]; mono?: boolean }) {
  if (lines.length === 0) return null
  return (
    <div className="grid grid-cols-[118px_1fr] gap-3 border-b border-border px-3.5 py-2.5 text-[13px] last:border-b-0">
      <dt className="pt-0.5 font-mono text-[10.5px] uppercase tracking-[0.08em] text-muted-foreground">{term}</dt>
      <dd className="m-0 flex flex-col gap-1">
        {lines.map((line, index) => (
          <p key={index} className={mono ? 'font-mono text-[12.5px]' : undefined}>
            {line}
          </p>
        ))}
      </dd>
    </div>
  )
}

function FeedLines({ feed, now }: { feed: FeedState; now: Date }) {
  return (
    <>
      <Line term={SHEET_SOURCE} lines={[sourceWhat(feed.source)]} mono />
      <Line term={SHEET_ASKS_FOR} lines={feed.describe.asks} />
      <Line term={SHEET_SHOWS} lines={[feed.describe.shows]} />
      <Line term={SHEET_REFRESHES} lines={refreshLines(feed, now)} />
    </>
  )
}

const NO_ENTRIES: readonly ToneEntry[] = []

export function HowMadeSheet({ open, onOpenChange, label, kind, feed, dashboard, tones = NO_ENTRIES }: HowMadeSheetProps) {
  const now = new Date()
  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent side="right" className="flex w-full flex-col gap-3.5 overflow-y-auto bg-popover sm:max-w-[460px]">
        <p className="pr-8 font-mono text-[10.5px] uppercase tracking-[0.1em] text-muted-foreground">{PART_WORDS[kind]}</p>
        <div className="overflow-hidden rounded-[10px] border-[1.5px] border-foreground">
          <div className="border-b-[1.5px] border-foreground px-3.5 py-3">
            <SheetDescription className="font-mono text-[10.5px] uppercase tracking-[0.12em] text-muted-foreground">
              {HOW_THIS_IS_MADE}
            </SheetDescription>
            <SheetTitle className="font-serif text-[22px] font-medium text-foreground">{label}</SheetTitle>
          </div>
          <dl className="m-0">
            {feed && <FeedLines feed={feed} now={now} />}
            <Line term={SHEET_TONES} lines={tones.length === 0 ? [] : [tonesLine(tones)]} />
            <Line term={SHEET_WHO} lines={whoLines(dashboard, feed)} />
            <Line term={SHEET_MADE_BY} lines={madeLines(dashboard, now)} />
          </dl>
          {feed && (
            <div className="flex items-start gap-2.5 border-t-[1.5px] border-foreground px-3.5 py-3 text-[13.5px] font-semibold">
              <Shield aria-hidden className="mt-0.5 h-3.5 w-3.5 flex-none" />
              <span>{promiseLine(feed)}</span>
            </div>
          )}
        </div>
        <p className="font-mono text-[10.5px] leading-[1.5] text-muted-foreground">{HOW_MADE_NOTE}</p>
      </SheetContent>
    </Sheet>
  )
}
