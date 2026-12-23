'use client'

/**
 * PRD-315 6.3: a long table a page at a time, with no scroll box inside the page. The rows are read already: turning a
 * page reads nothing.
 */
import { useState } from 'react'
import { ChevronLeft, ChevronRight } from 'lucide-react'

import { OUTLINE_BUTTON } from '@/components/shared/fold/chips'
import { Button } from '@/components/ui/button'

/** The rows on one page of a table. */
export const TABLE_PAGE_SIZE = 20

export interface PagedRows<Row> {
  readonly shown: readonly Row[]
  readonly total: number
  /** From 0. */
  readonly page: number
  readonly pages: number
  readonly turnTo: (page: number) => void
}

/** One page of the rows. Fewer rows than before bring the page back to the last one there is. */
export function usePagedRows<Row>(rows: readonly Row[], size: number = TABLE_PAGE_SIZE): PagedRows<Row> {
  const [asked, turnTo] = useState(0)
  const pages = Math.max(1, Math.ceil(rows.length / size))
  const page = Math.min(asked, pages - 1)
  return { shown: rows.slice(page * size, (page + 1) * size), total: rows.length, page, pages, turnTo }
}

interface TablePagerProps {
  readonly rows: Pick<PagedRows<unknown>, 'shown' | 'total' | 'page' | 'pages' | 'turnTo'>
  readonly size?: number
  /** What the rows are, for a screen reader: "Documents". */
  readonly label: string
}

/** "21 to 40 of 1,942", with Previous and Next; nothing when one page holds every row. */
export function TablePager({ rows, size = TABLE_PAGE_SIZE, label }: TablePagerProps) {
  const { shown, total, page, pages, turnTo } = rows
  if (pages < 2) return null
  const before = page * size
  return (
    <nav aria-label={`${label}, pages`} className="flex flex-wrap items-center justify-between gap-3">
      <p role="status" className="m-0 text-sm text-muted-foreground">
        {`${(before + 1).toLocaleString()} to ${(before + shown.length).toLocaleString()} of ${total.toLocaleString()}`}
      </p>
      <div className="flex items-center gap-2">
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={page === 0} onClick={() => turnTo(page - 1)}>
          <ChevronLeft className="mr-1 h-4 w-4" aria-hidden="true" />
          Previous
        </Button>
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={page >= pages - 1} onClick={() => turnTo(page + 1)}>
          Next
          <ChevronRight className="ml-1 h-4 w-4" aria-hidden="true" />
        </Button>
      </div>
    </nav>
  )
}
