'use client'

/**
 * PRD-315 1.14, 1.16 — a long list shows its first rows, then "Show more" with how many it shows of how many there
 * are. The section holds every row already: showing more reads nothing.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from './chips'
import { SHOW_MORE, shownOf } from './parts-copy'

/** The rows a list shows first, and how many each "Show more" adds. */
export const LIST_PAGE_SIZE = 20

export interface FirstRows<Row> {
  readonly shown: readonly Row[]
  readonly total: number
  /** One more page of rows. */
  readonly showMore: () => void
}

/** The first `size` rows, and one more page of them each time more are asked for. */
export function useFirstRows<Row>(rows: readonly Row[], size: number = LIST_PAGE_SIZE): FirstRows<Row> {
  const [pages, setPages] = useState(1)
  return { shown: rows.slice(0, pages * size), total: rows.length, showMore: () => setPages((now) => now + 1) }
}

export interface ShowMoreProps {
  readonly list: Pick<FirstRows<unknown>, 'shown' | 'total' | 'showMore'>
  readonly testId?: string
}

/** Under a list: the button and the count, while there are rows not shown; nothing once every row is. */
export function ShowMore({ list, testId = 'show-more' }: ShowMoreProps) {
  if (list.shown.length >= list.total) return null
  return (
    <div className="flex flex-wrap items-center gap-3 py-3" data-testid={testId}>
      <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={list.showMore}>{SHOW_MORE}</Button>
      <span className="text-[12.5px] text-muted-foreground">{shownOf(list.shown.length, list.total)}</span>
    </div>
  )
}
