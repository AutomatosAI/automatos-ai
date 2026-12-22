import { readFileSync } from 'node:fs'
import path from 'node:path'
import { createRef } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import { SearchInput } from '../search-input'

const ROOT = path.resolve(__dirname, '..', '..', '..')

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

  // PRD-315 2.18
  it('draws its icon and its spinner above the field, and lets a click through to it', () => {
    const { container } = render(<SearchInput value="" onChange={vi.fn()} loading />)
    const icons = Array.from(container.querySelectorAll('svg'))
    expect(icons).toHaveLength(2)
    for (const icon of icons) expect(icon).toHaveClass('absolute', 'z-10', 'pointer-events-none')
  })
})

describe('the search boxes built by hand on the same field', () => {
  it.each(['components/chatbot/sidebar.tsx', 'components/chatbot/sheet-artifact.tsx'])('%s draws its icon above the field too', (file) => {
    const icon = /<Search className="([^"]+)"/.exec(readFileSync(path.join(ROOT, file), 'utf8'))
    expect(icon?.[1].split(' ')).toEqual(expect.arrayContaining(['absolute', 'z-10', 'pointer-events-none']))
  })
})
