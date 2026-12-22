import { createRef } from 'react'
import { afterEach, describe, expect, it } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

import { Input } from '../input'

afterEach(cleanup)

describe('Input', () => {
  it('omits backdrop-blur and backdrop-filter background overrides so sibling icons are not obscured', () => {
    render(<Input aria-label="Email" />)
    const input = screen.getByRole('textbox', { name: 'Email' })

    expect(input.className).not.toMatch(/\bbackdrop-blur\b/)
    expect(input.className).not.toContain('supports-[backdrop-filter]')
  })

  it('preserves base styling, caller className overrides, and ref forwarding', () => {
    const ref = createRef<HTMLInputElement>()
    render(<Input ref={ref} aria-label="Username" className="pl-10 custom-input" />)
    const input = screen.getByRole('textbox', { name: 'Username' })

    expect(ref.current).toBe(input)
    expect(input.className).toContain('bg-background/50')
    expect(input.className).toContain('border-border/50')
    expect(input.className).toContain('focus-visible:ring-2')
    expect(input.className).toContain('pl-10')
    expect(input.className).toContain('custom-input')
  })
})
