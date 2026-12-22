import { createRef } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import { SearchInput } from '../search-input'

afterEach(cleanup)

describe('SearchInput', () => {
  it('renders a non-interactive decorative Search icon and an Input without backdrop-blur', () => {
    const { container } = render(
      <SearchInput value="" onChange={() => {}} placeholder="Search the marketplace..." ariaLabel="Search marketplace" />,
    )

    const input = screen.getByRole('textbox', { name: 'Search marketplace' })
    const icon = container.querySelector('svg')

    expect(icon).not.toBeNull()
    expect(icon).toHaveAttribute('aria-hidden', 'true')
    expect(icon?.getAttribute('class')).toContain('pointer-events-none')
    expect(input.className).not.toMatch(/\bbackdrop-blur\b/)
    expect(input.className).not.toContain('supports-[backdrop-filter]')
  })

  it('forwards ref and notifies onChange when typing', async () => {
    const ref = createRef<HTMLInputElement>()
    const onChange = vi.fn()
    render(<SearchInput ref={ref} value="" onChange={onChange} ariaLabel="Filter items" />)

    const input = screen.getByRole('textbox', { name: 'Filter items' })
    expect(ref.current).toBe(input)

    await userEvent.type(input, 'a')
    expect(onChange).toHaveBeenCalledWith('a')
  })
})
