/** A fill-in field keeps its box, and the cursor in it, while a long value is typed. */
import { useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'

import { PreviewDataForm } from '../PreviewDataForm'

const LONG = 'x'.repeat(81)

function Form({ start = {} }: { start?: Record<string, any> }) {
  const [data, setData] = useState(start)
  return <PreviewDataForm fields={['subject']} data={data} onChange={setData} missingOnFile={[]} onOpenBrandKit={vi.fn()} />
}

afterEach(cleanup)

describe('PreviewDataForm', () => {
  it('keeps the same box when the value passes the length of one line', () => {
    render(<Form />)
    const box = screen.getByLabelText('Subject')
    act(() => box.focus())
    fireEvent.change(box, { target: { value: LONG } })
    expect(screen.getByLabelText('Subject')).toBe(box)
    expect(document.activeElement).toBe(box)
    expect(box).toHaveValue(LONG)
  })

  it('gives a long value the taller box once the person has left the field', () => {
    render(<Form />)
    const box = screen.getByLabelText('Subject')
    act(() => box.focus())
    fireEvent.change(box, { target: { value: LONG } })
    act(() => box.blur())
    expect(screen.getByLabelText('Subject').tagName).toBe('TEXTAREA')
  })

  it('opens a value that is already long in the taller box', () => {
    render(<Form start={{ subject: LONG }} />)
    expect(screen.getByLabelText('Subject').tagName).toBe('TEXTAREA')
  })
})
