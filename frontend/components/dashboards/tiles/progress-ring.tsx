'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — a `Progress` drawn as a ring (its `ring`, chosen per tile): the share of
 * the target as an arc from twelve o'clock, clockwise, in the bar's own tokens, `primary` on a `secondary` track,
 * 8 px wide with round ends, 88 px across. It is the same progress bar to a screen reader as the bar: `role=
 * "progressbar"`, its three `aria-value` attributes and its name in words ("82 per cent"). A share over 100 fills the
 * ring and the words say the real share, as the bar does; nothing changes colour by how far it is.
 */
import { perCent } from '@/lib/dashboards/labels'

import { BAR_MAX, BAR_MIN, barFill } from './progress-data'

export const RING_SIZE = 88
const RING_STROKE = 8
const RADIUS = (RING_SIZE - RING_STROKE) / 2
const CIRCUMFERENCE = 2 * Math.PI * RADIUS
const CENTRE = RING_SIZE / 2
const START = -90

export function ProgressRing({ share }: { share: number }) {
  const fill = barFill(share)
  const drawn = (CIRCUMFERENCE * fill) / BAR_MAX
  return (
    <div
      role="progressbar"
      aria-valuemin={BAR_MIN}
      aria-valuemax={BAR_MAX}
      aria-valuenow={fill}
      aria-label={perCent(share)}
      className="flex-none"
      style={{ width: RING_SIZE, height: RING_SIZE }}
    >
      <svg aria-hidden width={RING_SIZE} height={RING_SIZE} viewBox={`0 0 ${RING_SIZE} ${RING_SIZE}`}>
        <circle cx={CENTRE} cy={CENTRE} r={RADIUS} fill="none" stroke="hsl(var(--secondary))" strokeWidth={RING_STROKE} />
        {fill > 0 && (
          <circle
            data-ring-arc
            cx={CENTRE}
            cy={CENTRE}
            r={RADIUS}
            fill="none"
            stroke="hsl(var(--primary))"
            strokeWidth={RING_STROKE}
            strokeLinecap="round"
            strokeDasharray={`${drawn} ${CIRCUMFERENCE}`}
            transform={`rotate(${START} ${CENTRE} ${CENTRE})`}
          />
        )}
      </svg>
    </div>
  )
}
