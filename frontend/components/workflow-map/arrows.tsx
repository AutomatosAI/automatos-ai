'use client'

import { useCallback, useEffect, useId, useState, type RefObject } from 'react'

import { cn } from '@/lib/utils'
import type { ChangeState, Picture, Place } from '@/types/workflows'

export const placeKey = ({ row, column }: Place) => `${row}-${column}`

interface Line {
  key: string
  path: string
  maybe: boolean
  state?: ChangeState
}

interface Box {
  x: number
  top: number
  bottom: number
}

/** A line from card to card, by the empty places between them, so that it never runs under a card. */
function pathThrough(points: Box[]): string {
  return points.slice(1).reduce((path, to, at) => {
    const from = points[at]
    const middle = (from.bottom + to.top) / 2
    return `${path}${path ? 'L' : 'M'}${from.x} ${from.bottom}C${from.x} ${middle} ${to.x} ${middle} ${to.x} ${to.top}`
  }, '')
}

function measure(map: HTMLElement, picture: Picture): Line[] {
  const outer = map.getBoundingClientRect()
  const boxes = new Map<string, Box>()
  map.querySelectorAll<HTMLElement>('[data-place]').forEach((spot) => {
    const box = spot.getBoundingClientRect()
    boxes.set(spot.dataset.place as string, { x: box.left + box.width / 2 - outer.left, top: box.top - outer.top, bottom: box.bottom - outer.top })
  })
  const places = Object.fromEntries(picture.cards.map((card) => [card.id, card.place]))
  return picture.arrows.flatMap((arrow): Line[] => {
    const points = [places[arrow.from], ...arrow.through, places[arrow.to]].map((place) => boxes.get(placeKey(place)))
    if (points.some((point) => point === undefined)) return []
    return [{ key: `${arrow.from} ${arrow.to}`, path: pathThrough(points as Box[]), maybe: arrow.maybe, state: arrow.state }]
  })
}

/** The arrows of a map, drawn behind its cards from where they are on screen. The drawing fills the map and never sizes it. */
export function Arrows({ map, picture }: { map: RefObject<HTMLElement>; picture: Picture }) {
  const [lines, setLines] = useState<Line[]>([])
  const head = useId()
  const draw = useCallback(() => {
    if (map.current) setLines(measure(map.current, picture))
  }, [map, picture])

  useEffect(() => {
    draw()
    if (!map.current || typeof ResizeObserver === 'undefined') return
    const watch = new ResizeObserver(draw)
    watch.observe(map.current)
    map.current.querySelectorAll('[data-place]').forEach((spot) => watch.observe(spot))
    return () => watch.disconnect()
  }, [draw, map])

  return (
    <svg aria-hidden="true" className="pointer-events-none absolute inset-0 h-full w-full text-muted-foreground max-md:hidden">
      <defs>
        <marker id={head} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
          <path d="M0 0L10 5L0 10z" fill="currentColor" />
        </marker>
      </defs>
      {lines.map(({ key, path, maybe, state }) => (
        <path
          key={key} d={path} fill="none" stroke="currentColor" strokeWidth={1.5} markerEnd={`url(#${head})`}
          strokeDasharray={state === 'gone' ? '1 5' : maybe ? '5 5' : undefined}
          className={cn(state === 'new' && 'text-success', state === 'gone' && 'text-destructive')}
        />
      ))}
    </svg>
  )
}
