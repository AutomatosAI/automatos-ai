/**
 * PRD-300 D24 — what the tests of editing in place share. The dashboard is drawn by the real surface (the A2UI
 * renderer on the dashboard catalogue), so each part's frame is the one the editor hangs on the part's place on the
 * grid. jsdom lays nothing out and has no drag event: every element's box is fixed at 400 by 200 at the top left, and
 * a drag event is the plain event Testing Library makes with the pointer's place written on it.
 */
import { createEvent, fireEvent, screen, within } from '@testing-library/react'
import { vi } from 'vitest'

import { partHandle, partMore } from '@/lib/dashboards/labels-in-place'

/** The box every element reports. */
export const BOX = { left: 0, top: 0, width: 400, height: 200 }
/** On a part's left half: before it. On its right half: after it. On a section's body, away from its edges: into it. */
export const BEFORE = { x: 50, y: 100 }
export const AFTER = { x: 350, y: 100 }
export const INTO = { x: 200, y: 100 }

export function fixBoxes(): void {
  const rect = { ...BOX, x: BOX.left, y: BOX.top, right: BOX.left + BOX.width, bottom: BOX.top + BOX.height, toJSON: () => BOX }
  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue(rect as DOMRect)
}

/** A `ResizeObserver` that measures every element at `width`. */
export function measuredAt(width: number) {
  return class Measured {
    private readonly report: (entries: readonly { contentRect: { width: number } }[]) => void
    constructor(report: (entries: readonly { contentRect: { width: number } }[]) => void) {
      this.report = report
    }
    observe(): void {
      this.report([{ contentRect: { width } }])
    }
    unobserve(): void {}
    disconnect(): void {}
  }
}

/** The edit frame of the part `id`. */
export const frame = (id: string): HTMLElement => screen.getByTestId(`frame-${id}`)

/** The ids of the framed parts, in the order they are drawn (a section's parts after it); under `id` when given. */
export function framed(id?: string): readonly string[] {
  const under: ParentNode = id === undefined ? document : frame(id)
  return Array.from(under.querySelectorAll('[data-part-frame]')).map((element) => element.getAttribute('data-part-frame') ?? '')
}

/** Starts dragging the part named `name` by its handle. */
export function startDrag(name: string): void {
  fireEvent.dragStart(screen.getByRole('img', { name: partHandle(name) }))
}

function dragEvent(id: string, type: 'dragOver' | 'drop', point: { x: number; y: number }): void {
  const target = frame(id)
  const event = createEvent[type](target)
  Object.defineProperties(event, { clientX: { value: point.x }, clientY: { value: point.y } })
  fireEvent(target, event)
}

/** Drags over the part `id` at `point`. */
export function dragOver(id: string, point: { x: number; y: number }): void {
  dragEvent(id, 'dragOver', point)
}

/** Drags over the part `id` at `point`, and drops there. */
export function dropOn(id: string, point: { x: number; y: number }): void {
  dragEvent(id, 'dragOver', point)
  dragEvent(id, 'drop', point)
}

/** Opens the "More" of the part named `name`. */
export async function openMore(name: string): Promise<HTMLElement> {
  fireEvent.click(screen.getByRole('button', { name: partMore(name) }))
  return screen.findByTestId('part-more')
}

/** The "More" open now (drawn again after each change). */
export const more = (): HTMLElement => screen.getByTestId('part-more')

/** Clicks the title `words`, types `typed` and ends with `key` (Enter keeps it, Escape does not). */
export function retitle(words: string, typed: string, label: string, key: 'Enter' | 'Escape' = 'Enter'): void {
  fireEvent.click(screen.getByRole('button', { name: words }))
  const field = screen.getByRole('textbox', { name: label })
  fireEvent.change(field, { target: { value: typed } })
  fireEvent.keyDown(field, { key })
}

/** The sentence a refused edit says on the part `id`. */
export const refusedOn = (id: string): HTMLElement => within(frame(id)).getByTestId('part-refused')
