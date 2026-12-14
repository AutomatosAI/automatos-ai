'use client'

/**
 * PRD-300 §5.2 (US-210) — the list beside a whole's picture (parts, pie, donut, funnel): each part's colour, its name,
 * its value and its share, so the chart reads without colour. "Other" comes last, in the quiet ink. A screen reader
 * reads the chart's text alternative and its table instead, so the list is hidden from it.
 */
import type { ChartPart } from './chart-folds'

export function PartList({ parts }: { parts: readonly ChartPart[] }) {
  return (
    <ul aria-hidden className="grid min-w-0 grid-cols-[auto_1fr_auto_auto] items-center gap-x-2.5 gap-y-1 text-[12.5px]">
      {parts.map((part) => (
        <li key={part.index} className="contents">
          <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: part.colour }} />
          <span className="min-w-0 break-words">{part.label}</span>
          <span className="text-right font-mono tabular-nums">{part.shown}</span>
          <span className="text-right font-mono tabular-nums text-muted-foreground">{part.share}</span>
        </li>
      ))}
    </ul>
  )
}

/** A part's readout under the pointer. */
export function partTip(part: ChartPart) {
  return { title: part.label, lines: [{ colour: part.colour, name: part.share, value: part.shown }] }
}
