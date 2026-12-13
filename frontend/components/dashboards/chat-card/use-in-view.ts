'use client'

/**
 * PRD-300 (owner's decision of 13 Dec 2026) — whether a dashboard tile in the chat has come into view: false until any
 * of its box is on screen, then true for as long as it is mounted (it is never asked again by scrolling away and back).
 * A long chat's older cards are not read until the person scrolls to them. A browser with no IntersectionObserver
 * reads every card as in view.
 */
import { useEffect, useRef, useState, type RefObject } from 'react'

export interface InView<T extends Element> {
  readonly ref: RefObject<T>
  readonly seen: boolean
}

function canObserve(): boolean {
  return typeof IntersectionObserver !== 'undefined'
}

export function useInView<T extends Element>(): InView<T> {
  const ref = useRef<T>(null)
  const [seen, setSeen] = useState(() => !canObserve())
  useEffect(() => {
    const node = ref.current
    if (seen || node === null || !canObserve()) return
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) setSeen(true)
    })
    observer.observe(node)
    return () => observer.disconnect()
  }, [seen])
  return { ref, seen }
}
