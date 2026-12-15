'use client'

/**
 * PRD-300 §5.2 (US-210) — a `Chart` of kind `parts`: the first series' points as one divided bar and a list of label,
 * value and per cent, so it reads without colour. At most five parts: with more, the four largest and "Other", every
 * share of the true whole (./chart-folds.ts; the 14 Dec 2026 ruling 3). The parts touch with a 2 px gap in the
 * card's colour; the pointer over a part shows its readout. Plain markup; a screen reader reads the chart's text
 * alternative, which names every part and its share, and its table.
 */
import type { ChartPart } from './chart-folds'
import { PartList, partTip } from './chart-part-list'
import { MarkTip, useMarkTip } from './chart-tip'

export function PartsChart({ parts }: { parts: readonly ChartPart[] }) {
  const { placed, marks } = useMarkTip()
  return (
    <>
      <div aria-hidden className="flex h-7 gap-0.5 overflow-hidden rounded-[5px] bg-card">
        {parts.map((part) => (
          <span key={part.index} className="block h-full" style={{ flex: `${part.value} 1 0`, background: part.colour }} {...marks(partTip(part))} />
        ))}
      </div>
      <PartList parts={parts} />
      <MarkTip placed={placed} />
    </>
  )
}
