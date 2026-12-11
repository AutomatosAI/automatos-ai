'use client'

/**
 * PRD-300 US-230 — a `List`'s content: a list to scan. Each row has its title, the second line quieter under it, the
 * status as a small chip in words, and the time at the row's end in mono; a rule under each row but the last. A
 * status whose word the list's `tones` holds (D22) is drawn in that tone's ink, by meaning as a `Stat`'s change is:
 * `success` for good, the warning ink for warn, `destructive` for bad; any other status in the neutral look of the
 * frame's plain chip. The chip keeps its shape and its edge, and the word is always written in full, so nothing rests
 * on the colour.
 * The footer says "Showing n of total" (or "Showing n") from the feed's shaped data, as a `Table`'s does. A list
 * written into the page with no items says there is nothing to show, in the `Table`'s own words. Every part is text:
 * no link, no markup, whatever a document or a connected app holds.
 */
import type { StatusTone } from '@/lib/a2ui/limits'
import { NOTHING_TO_SHOW } from '@/lib/dashboards/labels'
import { tonesOf } from '@/lib/dashboards/status-tones'
import type { FeedData } from '@/lib/dashboards/types'
import { cn } from '@/lib/utils'

import { listRowsOf, type ListRow } from './list-data'
import { tableFooter } from './table-data'
import { WARN_INK } from './tile-state-line'

export interface ListViewProps {
  readonly items: unknown
  readonly limit?: number
  /** The list's `tones` as the page holds them; none for a list with no status colours. */
  readonly tones?: unknown
  readonly data: FeedData | null | undefined
  readonly showsFigures: boolean
}

/** The frame's plain chip: its shape and edge are the same for every status. */
const STATUS_CHIP =
  'inline-flex h-[22px] flex-none items-center whitespace-nowrap rounded-full border border-border px-2 text-[11.5px] font-medium'
/** The ink of a status with no tone. */
const NEUTRAL_INK = 'text-foreground'
/** The ink of each tone, by meaning, as the tiles already draw them on their surface. */
export const TONE_INK: Readonly<Record<StatusTone, string>> = {
  good: 'text-success',
  warn: WARN_INK,
  bad: 'text-destructive',
}

function Row({ row }: { row: ListRow }) {
  return (
    <li className="flex items-start gap-2.5 border-b border-border py-[9px] last:border-b-0">
      <div className="min-w-0 flex-1">
        <p className="break-words text-[13.5px] font-medium">{row.title}</p>
        {row.second !== '' && <p className="break-words text-[12.5px] text-muted-foreground">{row.second}</p>}
      </div>
      {row.status !== '' && <span className={cn(STATUS_CHIP, row.tone === null ? NEUTRAL_INK : TONE_INK[row.tone])}>{row.status}</span>}
      {row.time !== '' && (
        <span className="min-w-[78px] flex-none pt-0.5 text-right font-mono text-[11px] text-muted-foreground">{row.time}</span>
      )}
    </li>
  )
}

export function ListView({ items, limit, tones, data, showsFigures }: ListViewProps) {
  if (!showsFigures || !Array.isArray(items)) return null
  const rows = listRowsOf(items, limit, new Date(), {}, tonesOf(tones))
  if (rows.length === 0) return <p className="text-[13px] text-muted-foreground">{NOTHING_TO_SHOW}</p>
  return (
    <>
      <ul className="m-0 list-none p-0">
        {rows.map((row, index) => (
          <Row key={index} row={row} />
        ))}
      </ul>
      <p className="font-mono text-[10.5px] text-muted-foreground">{tableFooter(rows.length, data)}</p>
    </>
  )
}
