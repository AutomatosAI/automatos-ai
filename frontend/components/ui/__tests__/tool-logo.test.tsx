/**
 * A tool's mark is its logo, or an emoji when it has none or the logo does not load. It draws no icon by name: looking
 * one up needs every icon there is, on every page that shows a tool.
 */
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { ToolLogo } from '../tool-logo'

describe('ToolLogo', () => {
  it('draws the emoji for the name without a logo, and when the logo does not load', () => {
    const { rerender } = render(<ToolLogo name="GitHub" />)
    expect(screen.getByText('🐙')).toBeInTheDocument()

    rerender(<ToolLogo name="GitHub" logo="/logos/github.png" />)
    fireEvent.error(screen.getByAltText('GitHub logo'))
    expect(screen.getByText('🐙')).toBeInTheDocument()
  })

  it('brings no icon library with it', () => {
    expect(readFileSync(path.resolve(__dirname, '../tool-logo.tsx'), 'utf8')).not.toMatch(/from 'lucide-react'/)
  })
})
