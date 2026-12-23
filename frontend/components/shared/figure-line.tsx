/**
 * PRD-315 6.10: a page's figures as one slim line above its content, in place of a row of tiles: "1,942 files, 8,000
 * chunks, 12 failed". It is text, so it wraps on a phone and never makes the page scroll sideways.
 */
import type { ReactNode } from 'react'

import { cn } from '@/lib/utils'

export interface Figure {
  /** The figure as it is read, already written out: "1,942", "82%", or a dash when it could not be read. */
  readonly value: ReactNode
  /** What it counts, after it: "files", "processed today". It also tells one figure from another. */
  readonly words: string
  /** A colour token for the value, where the figure asks for attention. */
  readonly tone?: string
}

interface FigureLineProps {
  /** What the figures are about, for a screen reader. */
  readonly label: string
  readonly figures: readonly Figure[]
  readonly className?: string
}

const LINE_CLASS =
  'm-0 flex list-none flex-wrap items-center gap-x-5 gap-y-1 rounded-[10px] border border-border bg-card px-4 py-2 text-[13px] text-muted-foreground'

export function FigureLine({ label, figures, className }: FigureLineProps) {
  return (
    <ul aria-label={label} className={cn(LINE_CLASS, className)}>
      {figures.map(({ value, words, tone }) => (
        <li key={words}>
          <span className={cn('font-semibold tabular-nums text-foreground', tone)}>{value}</span>
          {` ${words}`}
        </li>
      ))}
    </ul>
  )
}
