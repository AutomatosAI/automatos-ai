'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — `funnel`: the first series' stages, largest first, at most eight (the
 * chart's footer says how many there were). Each stage is a bar centred on one axis, as wide as its share of the first
 * stage, a row as tall as a row of bars across, the rows apart by the 2 px surface gap, the corners the bars have.
 * Its name sits before it and its value and share of the first after it, in the text inks, so it reads without
 * colour; the fill is `chart-1`, darkest at the first stage and lighter down the funnel (./chart-colours.ts
 * `ordinalStep`). The pointer over a stage shows its readout. Plain markup.
 */
import { ordinalStep } from './chart-colours'
import type { ChartPart } from './chart-folds'
import { BAR_RADIUS, ROW_HEIGHT } from './chart-marks'
import { MarkTip, useMarkTip } from './chart-tip'

const WHOLE = 100

export function FunnelChart({ stages }: { stages: readonly ChartPart[] }) {
  const { placed, marks } = useMarkTip()
  const first = stages[0]?.value ?? 0
  return (
    <>
      <ul aria-hidden className="grid grid-cols-[minmax(0,auto)_minmax(0,1fr)_auto_auto] items-center gap-x-2.5 gap-y-0.5 text-[12.5px]">
        {stages.map((stage) => {
          const colour = ordinalStep(stage.index, stages.length)
          const width = first === 0 ? 0 : (stage.value / first) * WHOLE
          return (
            <li key={stage.index} className="contents">
              <span className="min-w-0 truncate" title={stage.label}>{stage.label}</span>
              <span className="flex justify-center" style={{ height: ROW_HEIGHT }}>
                <span
                  className="block h-full"
                  style={{ width: `${width}%`, background: colour, borderRadius: BAR_RADIUS }}
                  {...marks({ title: stage.label, lines: [{ colour, name: stage.share, value: stage.shown }] })}
                />
              </span>
              <span className="text-right font-mono tabular-nums">{stage.shown}</span>
              <span className="text-right font-mono tabular-nums text-muted-foreground">{stage.share}</span>
            </li>
          )
        })}
      </ul>
      <MarkTip placed={placed} />
    </>
  )
}
