'use client'

/**
 * PRD-300 §5.14 (US-210) — the width an element is drawn at, measured with a `ResizeObserver`, so a dashboard lays
 * its rows out by its own width (a panel beside it changes it) and a chart draws at its tile's width. Null until it
 * is measured, and where the browser has no `ResizeObserver` (jsdom has none): a caller then draws its widest
 * layout, and a chart draws no marks.
 */
import { useEffect, useState, type RefObject } from 'react'

function widthOf(entries: readonly ResizeObserverEntry[]): number | null {
  const last = entries[entries.length - 1]
  return last === undefined ? null : Math.round(last.contentRect.width)
}

export function useElementWidth(ref: RefObject<HTMLElement>): number | null {
  const [width, setWidth] = useState<number | null>(null)

  useEffect(() => {
    const element = ref.current
    if (element === null || typeof ResizeObserver === 'undefined') return undefined
    const observer = new ResizeObserver((entries) => {
      const next = widthOf(entries)
      if (next !== null) setWidth(next)
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [ref])

  return width
}
