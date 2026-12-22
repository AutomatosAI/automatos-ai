/** PRD-315 6.3: a table a page at a time. The pages are of the rows it is handed: fewer rows never leave an empty page. */
import { act, cleanup, render, renderHook, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { TablePager, usePagedRows } from '../table-pager'

const rows = (count: number) => Array.from({ length: count }, (_, index) => index + 1)

afterEach(cleanup)

describe('usePagedRows', () => {
  it('goes back to the last page there is when there are fewer rows', () => {
    const { result, rerender } = renderHook(({ list }) => usePagedRows(list, 20), { initialProps: { list: rows(45) } })
    act(() => result.current.turnTo(2))
    expect(result.current.shown).toEqual([41, 42, 43, 44, 45])
    rerender({ list: rows(25) })
    expect(result.current).toMatchObject({ page: 1, pages: 2, total: 25, shown: [21, 22, 23, 24, 25] })
  })

  it('has one empty page when there are no rows', () => {
    const { result } = renderHook(() => usePagedRows([], 20))
    expect(result.current).toMatchObject({ page: 0, pages: 1, total: 0, shown: [] })
  })
})

describe('TablePager', () => {
  const list = (count: number, page: number) => ({ shown: rows(20), total: count, page, pages: Math.ceil(count / 20), turnTo: () => undefined })

  it('says which rows these are of how many', () => {
    render(<TablePager rows={list(1942, 1)} label="Documents" />)
    expect(screen.getByRole('navigation', { name: 'Documents, pages' })).toHaveTextContent('21 to 40 of 1,942')
  })

  it('draws nothing for one page', () => {
    const { container } = render(<TablePager rows={list(20, 0)} label="Documents" />)
    expect(container).toBeEmptyDOMElement()
  })
})
