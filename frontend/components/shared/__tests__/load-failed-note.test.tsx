import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { LoadFailedNote } from '../load-failed-note'

afterEach(cleanup)

it('keeps the button, and the keyboard on it, while it tries again', () => {
  const onRetry = vi.fn()
  const { rerender } = render(<LoadFailedNote error="Could not load." loading={false} onRetry={onRetry} />)
  const button = screen.getByRole('button', { name: 'Try again' })
  button.focus()
  rerender(<LoadFailedNote error={null} loading onRetry={onRetry} />)
  expect(document.activeElement).toBe(button)
  fireEvent.click(button)
  expect(onRetry).not.toHaveBeenCalled()
  rerender(<LoadFailedNote error={null} loading={false} onRetry={onRetry} />)
  expect(screen.queryByRole('button')).toBeNull()
})

it('says nothing during a first load, or a later one after it worked', () => {
  const { container, rerender } = render(<LoadFailedNote error={null} loading onRetry={vi.fn()} />)
  expect(container.textContent).toBe('')
  rerender(<LoadFailedNote error="Could not load." loading={false} onRetry={vi.fn()} />)
  rerender(<LoadFailedNote error={null} loading={false} onRetry={vi.fn()} />)
  rerender(<LoadFailedNote error={null} loading onRetry={vi.fn()} />)
  expect(container.textContent).toBe('')
})
