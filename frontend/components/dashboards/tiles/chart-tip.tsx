'use client'

/**
 * PRD-300, more chart kinds (14 Dec 2026) — the readout under a pointer, on every mark of every kind. One look for all:
 * the point's name in `muted-foreground`, then each value strong in mono `foreground`, its series named beside a short
 * line key in the series' colour (text never wears the series' colour). `ChartTip` is the chart library's content for
 * its kinds; `MarkTip` is the same box for the kinds drawn in plain markup (parts, funnel, heatmap), placed in the
 * chart's box where the pointer is. A screen reader reads every value from the chart's table (./chart-table.tsx).
 */
import { useCallback, useState, type PointerEvent, type ReactNode } from 'react'

import { dateValue, formatValue, readsAsMoment, type ValueFormat } from '@/lib/dashboards/format'

export interface TipLine {
  readonly colour: string
  readonly name: string
  readonly value: string
}

export interface TipContent {
  readonly title: string
  readonly lines: readonly TipLine[]
}

const BOX = 'pointer-events-none min-w-[120px] rounded-md border border-border bg-popover px-2.5 py-1.5 text-[12px] text-popover-foreground shadow-sm'

function TipBox({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className={BOX}>
      {title !== '' && <p className="mb-1 font-mono text-[10.5px] text-muted-foreground">{title}</p>}
      <ul className="flex flex-col gap-0.5">{children}</ul>
    </div>
  )
}

function TipRow({ line }: { line: TipLine }) {
  return (
    <li className="flex items-center gap-2">
      <span aria-hidden className="inline-block h-0.5 w-3 flex-none rounded-full" style={{ background: line.colour }} />
      <span className="min-w-0 flex-1 text-muted-foreground">{line.name}</span>
      <span className="font-mono font-medium tabular-nums text-foreground">{line.value}</span>
    </li>
  )
}

/** A readout's content as a box. */
export function TipView({ content }: { content: TipContent }) {
  return (
    <TipBox title={content.title}>
      {content.lines.map((line, index) => (
        <TipRow key={index} line={line} />
      ))}
    </TipBox>
  )
}

interface TipEntry {
  readonly name?: string | number
  readonly value?: unknown
  readonly color?: string
  readonly payload?: unknown
}

export interface ChartTipProps {
  readonly active?: boolean
  readonly payload?: readonly TipEntry[]
  readonly label?: unknown
  readonly format?: ValueFormat
}

function entryColour(entry: TipEntry): string {
  const payload = entry.payload as { readonly fill?: unknown } | undefined
  if (typeof payload?.fill === 'string') return payload.fill
  return entry.color ?? 'currentColor'
}

/** A point's name as read: a moment as "21 Dec, 09:00" (PRD-315 2.10), anything else as given. */
function pointName(label: unknown): string {
  if (label === undefined) return ''
  return readsAsMoment(label) ? dateValue(label, true) : String(label)
}

/** The chart library's readout: its point's name and each series' value. */
export function ChartTip({ active, payload, label, format }: ChartTipProps) {
  if (active !== true || payload === undefined || payload.length === 0) return null
  const lines = payload.map((entry) => ({
    colour: entryColour(entry),
    name: String(entry.name ?? ''),
    value: formatValue(entry.value, format),
  }))
  return <TipView content={{ title: pointName(label), lines }} />
}

interface Placed {
  readonly content: TipContent
  readonly x: number
  readonly y: number
}

/** A pointer's offset from the chart box that holds the mark (`data-mark-tips`). */
function offsetIn(event: PointerEvent<Element>): { x: number; y: number } {
  const box = event.currentTarget.closest('[data-mark-tips]')?.getBoundingClientRect()
  return { x: event.clientX - (box?.left ?? 0), y: event.clientY - (box?.top ?? 0) }
}

/** The readout of the plain-markup kinds: what is under the pointer, and the handlers each mark takes. */
export function useMarkTip() {
  const [placed, setPlaced] = useState<Placed | null>(null)
  const onLeave = useCallback(() => setPlaced(null), [])
  const marks = useCallback(
    (content: TipContent) => ({
      onPointerMove: (event: PointerEvent<Element>) => setPlaced({ content, ...offsetIn(event) }),
      onPointerLeave: onLeave,
    }),
    [onLeave],
  )
  return { placed, marks }
}

const TIP_OFFSET = 12

/** Where the markup readout is drawn: beside the pointer, inside the chart's box. */
export function MarkTip({ placed }: { placed: Placed | null }) {
  if (placed === null) return null
  return (
    <div className="pointer-events-none absolute z-10" style={{ left: placed.x + TIP_OFFSET, top: placed.y + TIP_OFFSET }}>
      <TipView content={placed.content} />
    </div>
  )
}
