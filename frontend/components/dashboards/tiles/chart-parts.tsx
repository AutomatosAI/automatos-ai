'use client'

/**
 * PRD-300 §5.2 (US-210) — a `Chart` of kind `parts`: the first series' points as one divided bar and a list of
 * label, value and per cent, never a pie, so it reads without colour. At most five parts (./chart-data.ts chooses
 * them). Plain markup; a screen reader reads the chart's text alternative, which names every part and its share.
 */
import { cn } from '@/lib/utils'

import type { ChartPart } from './chart-data'

/** The parts' colours, in order: the theme's chart tokens as Tailwind classes. */
const PART_FILLS: readonly string[] = ['bg-chart-1', 'bg-chart-2', 'bg-chart-3', 'bg-chart-4', 'bg-chart-5']

export function PartsChart({ parts }: { parts: readonly ChartPart[] }) {
  return (
    <>
      <div aria-hidden className="flex h-7 gap-0.5 overflow-hidden rounded-[5px] bg-card">
        {parts.map((part) => (
          <span key={part.index} title={part.label} className={cn('block h-full', PART_FILLS[part.index])} style={{ flex: `${part.value} 1 0` }} />
        ))}
      </div>
      <ul aria-hidden className="grid grid-cols-[auto_1fr_auto_auto] items-center gap-x-2.5 gap-y-1 text-[12.5px]">
        {parts.map((part) => (
          <li key={part.index} className="contents">
            <span className={cn('inline-block h-2.5 w-2.5 rounded-sm', PART_FILLS[part.index])} />
            <span className="min-w-0 break-words">{part.label}</span>
            <span className="text-right font-mono tabular-nums">{part.shown}</span>
            <span className="text-right font-mono tabular-nums text-muted-foreground">{part.share}</span>
          </li>
        ))}
      </ul>
    </>
  )
}
