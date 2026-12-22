/**
 * PRD-315 1.14, 1.16 — a long list shows its first rows and says how many there are; Show more adds as many again;
 * once every row shows there is nothing under the list, and a short list never has it.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { LIST_PAGE_SIZE, ShowMore, useFirstRows } from '../show-more'

const rowsOf = (count: number) => Array.from({ length: count }, (_, index) => `Row ${index + 1}`)

function List({ rows, size }: { readonly rows: readonly string[]; readonly size?: number }) {
  const list = useFirstRows(rows, size)
  return (
    <>
      <ul>{list.shown.map((row) => <li key={row}>{row}</li>)}</ul>
      <ShowMore list={list} />
    </>
  )
}

const shown = () => screen.queryAllByRole('listitem').length

afterEach(() => cleanup())

describe('a long list', () => {
  it('shows its first rows and the count, then as many again, then all of them and no button', () => {
    render(<List rows={rowsOf(12)} size={5} />)
    expect(shown()).toBe(5)
    expect(screen.getByText('5 of 12 shown')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    expect(shown()).toBe(10)
    expect(screen.getByText('10 of 12 shown')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    expect(shown()).toBe(12)
    expect(screen.queryByTestId('show-more')).toBeNull()
  })

  it('shows LIST_PAGE_SIZE rows when the list names no size', () => {
    render(<List rows={rowsOf(LIST_PAGE_SIZE + 1)} />)
    expect(shown()).toBe(LIST_PAGE_SIZE)
  })

  it('keeps the rows shown when the list is read again with more in it', () => {
    const { rerender } = render(<List rows={rowsOf(12)} size={5} />)
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    rerender(<List rows={rowsOf(13)} size={5} />)
    expect(shown()).toBe(10)
    expect(screen.getByText('10 of 13 shown')).toBeInTheDocument()
  })
})

describe('a short list', () => {
  it('has nothing under it, whether it fits exactly or is empty', () => {
    render(<List rows={rowsOf(5)} size={5} />)
    expect(shown()).toBe(5)
    expect(screen.queryByRole('button')).toBeNull()
    cleanup()
    render(<List rows={[]} size={5} />)
    expect(screen.queryByRole('button')).toBeNull()
  })
})
