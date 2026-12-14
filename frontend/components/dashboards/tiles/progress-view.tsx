'use client'

/**
 * PRD-300 US-231 — a `Progress`'s content: the figure in mono 32, written by the tile's `format` as a `Stat`'s value
 * is; beside it, quieter, "of" the target and the unit; under it a bar (`role="progressbar"`, its three `aria-value`
 * attributes and its name in words, "82 per cent") in the `primary` token on `secondary`; under the bar the share in
 * figures ("82%"), and that the target is set on the tile by a manager when the page holds the number itself, on a
 * dashboard only: a module's page binds nothing and no manager sets its target, so there the line is left out. Nothing
 * changes colour by how far it is. No figure, no target, or a target of zero or less draws no bar: a sentence says
 * why. While the tile shows its state's line alone, the figure is a dash, as a `Stat`'s is.
 *
 * More chart kinds (14 Dec 2026): with `ring`, the share is drawn as a ring (./progress-ring.tsx) instead of the bar,
 * beside the figure from a 240 px box up and above it when narrower; the share line stays under the figure.
 */
import { useRef } from 'react'

import { formatValue, type ValueFormat } from '@/lib/dashboards/format'
import { ofTarget, perCent, shareLine } from '@/lib/dashboards/labels'

import { BAR_MAX, BAR_MIN, barFill, progressOf, type ProgressFacts } from './progress-data'
import { ProgressRing } from './progress-ring'
import { Figure } from './stat-view'
import { useSurfaceFacts } from './surface-context'
import { useElementWidth } from './use-element-width'

/** From this box width up the ring sits beside the figure. */
const RING_BESIDE_FROM = 240

export interface ProgressViewProps {
  readonly value: unknown
  readonly of: unknown
  readonly unit?: string
  readonly format?: ValueFormat
  /** True when the page holds the target as a number (a manager typed it), not a binding. */
  readonly targetOnTile: boolean
  /** Draw the share as a ring, not a bar. */
  readonly ring?: boolean
  readonly showsFigures: boolean
}

function Bar({ share, targetOnTile }: { share: number; targetOnTile: boolean }) {
  const fill = barFill(share)
  return (
    <>
      <div
        role="progressbar"
        aria-valuemin={BAR_MIN}
        aria-valuemax={BAR_MAX}
        aria-valuenow={fill}
        aria-label={perCent(share)}
        className="h-2 overflow-hidden rounded bg-secondary"
      >
        <div className="h-full bg-primary" style={{ width: `${fill}%` }} />
      </div>
      <p className="text-[12.5px] text-muted-foreground">{shareLine(share, targetOnTile)}</p>
    </>
  )
}

function FigureLine({ facts, unit, format }: { facts: ProgressFacts; unit?: string; format?: ValueFormat }) {
  const figure = facts.value === null ? '' : formatValue(facts.value, format)
  return (
    <div className="flex flex-wrap items-baseline gap-x-2">
      <Figure text={figure} />
      {facts.target !== null && (
        <span className="text-[18px] text-muted-foreground">{ofTarget(formatValue(facts.target, format), unit ?? null)}</span>
      )}
    </div>
  )
}

interface RingedProps {
  readonly facts: ProgressFacts & { readonly share: number }
  readonly unit?: string
  readonly format?: ValueFormat
  readonly onTile: boolean
}

/** The figure and its ring: side by side from a 240 px box up (and while unmeasured), the ring above it narrower. */
function Ringed({ facts, unit, format, onTile }: RingedProps) {
  const box = useRef<HTMLDivElement>(null)
  const width = useElementWidth(box)
  const beside = width === null || width >= RING_BESIDE_FROM
  return (
    <div ref={box} data-progress-ring className={beside ? 'flex items-center gap-4' : 'flex flex-col items-start gap-2'}>
      <ProgressRing share={facts.share} />
      <div className="flex min-w-0 flex-col gap-1.5">
        <FigureLine facts={facts} unit={unit} format={format} />
        <p className="text-[12.5px] text-muted-foreground">{shareLine(facts.share, onTile)}</p>
      </div>
    </div>
  )
}

export function ProgressView({ value, of, unit, format, targetOnTile, ring, showsFigures }: ProgressViewProps) {
  const { look } = useSurfaceFacts()
  if (!showsFigures) return <Figure text="" />
  const facts = progressOf(value, of)
  const onTile = targetOnTile && look !== 'module'
  if (ring === true && facts.share !== null) return <Ringed facts={{ ...facts, share: facts.share }} unit={unit} format={format} onTile={onTile} />
  return (
    <>
      <FigureLine facts={facts} unit={unit} format={format} />
      {facts.share === null ? (
        <p className="text-[12.5px] text-muted-foreground">{facts.why}</p>
      ) : (
        <Bar share={facts.share} targetOnTile={onTile} />
      )}
    </>
  )
}
