/**
 * PRD-287 §4.4 — how the list is picked from: one model (the popup behind the closed field), or
 * several with tick boxes and an optional maximum (the several-at-once form), or nothing at all:
 * the list read and searched in a page (Settings → Models, "All models", §4.5).
 */
import type { KeyboardEvent } from 'react'

import { isChoosable, isSameRoute } from './model-types'
import type { CatalogModel, ModelRoute, ModelValue } from './model-types'

export type PickMode =
  | { kind: 'one'; current: ModelValue | null; onPick: (model: CatalogModel) => void }
  | { kind: 'many'; selected: readonly ModelRoute[]; max: number | null; onToggle: (model: CatalogModel) => void }
  | { kind: 'read' }

/** The list to read: no pick button, no tick box, no "Choose this model". */
export const READ_ONLY: PickMode = { kind: 'read' }

/** The model in use (one) or ticked (many). */
export function isPicked(mode: PickMode, model: CatalogModel): boolean {
  if (mode.kind === 'read') return false
  if (mode.kind === 'one') return isSameRoute(mode.current, model)
  return mode.selected.some((route) => isSameRoute(route, model))
}

/** A model can be ticked when it can be chosen and, unless already ticked, the maximum is not reached. */
export function canTick(mode: Extract<PickMode, { kind: 'many' }>, model: CatalogModel): boolean {
  if (isPicked(mode, model)) return true
  if (!isChoosable(model)) return false
  return mode.max === null || mode.selected.length < mode.max
}

/** The attribute every focusable row carries, so the arrow keys can walk the list. */
export const ROW_ATTRIBUTE = 'data-model-row'
const ROW_SELECTOR = `[${ROW_ATTRIBUTE}]`

/** ArrowDown and ArrowUp move the focus to the next or the previous row of the list. */
export function moveRowFocus(event: KeyboardEvent<HTMLElement>): void {
  if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
  const rows = Array.from(event.currentTarget.querySelectorAll<HTMLElement>(ROW_SELECTOR))
  const index = rows.findIndex((row) => row === document.activeElement)
  if (index < 0) return
  const next = rows[index + (event.key === 'ArrowDown' ? 1 : -1)]
  if (!next) return
  event.preventDefault()
  next.focus()
}
