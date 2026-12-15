/**
 * PRD-308 §5.4 — a live feed's warn and critical levels, drawn on a chart as one dashed line each across the value
 * axis: level across for values up the side, upright for bars across. The axis stretches to hold a level the figures
 * are still under.
 *
 * A level is one series' value (the server compares each series' latest figure with it), so it is drawn only where a
 * mark's height is one series' value. A stack of two or more series stands at their total, and a line there would
 * read as crossed when no series has crossed it, so such a stack draws none.
 */
import { ReferenceLine } from 'recharts'

import type { ChartKind } from '@/lib/a2ui/limits'
import type { FeedThresholds } from '@/lib/dashboards/types'

const WARN_INK = 'hsl(var(--warn-ink))'
const DESTRUCTIVE = 'hsl(var(--destructive))'
const DASH = '4 4'
const LABEL_SIZE = 10.5

const LEVELS = [
  { name: 'warn', said: 'Warn', ink: WARN_INK },
  { name: 'critical', said: 'Critical', ink: DESTRUCTIVE },
] as const

/** True where a mark's height is one series' value, so a level can be read against it. */
function readsOneValue(kind: ChartKind, count: number): boolean {
  return count < 2 || (kind !== 'bar-stacked' && kind !== 'area-stacked')
}

/** The lines of a chart's levels, one for each level given; none for a stack of two or more series. */
export function thresholdLines(kind: ChartKind, count: number, thresholds?: FeedThresholds | null) {
  if (!thresholds || !readsOneValue(kind, count)) return []
  return LEVELS.flatMap(({ name, said, ink }) => {
    const level = thresholds[name]
    if (level === undefined) return []
    return [
      <ReferenceLine
        key={name}
        {...(kind === 'bar-horizontal' ? { x: level } : { y: level })}
        ifOverflow="extendDomain"
        stroke={ink}
        strokeDasharray={DASH}
        label={{ value: said, position: 'insideTopRight', fill: ink, fontSize: LABEL_SIZE }}
      />,
    ]
  })
}
