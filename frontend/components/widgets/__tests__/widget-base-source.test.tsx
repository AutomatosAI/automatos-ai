/**
 * PRD-315 5.7: the badge beside a canvas window's title says where it came from in words, never a tool's own name.
 */
import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import type { WidgetSource } from '../types'
import { WidgetBase } from '../WidgetBase'

function draw(source: WidgetSource) {
  return render(<WidgetBase title="Results" metadata={{ source, createdAt: new Date(0) }}>Rows</WidgetBase>)
}

describe('the badge beside the title', () => {
  it('says what a tool did', () => {
    draw({ type: 'tool', name: 'platform_query_database' })
    expect(screen.getByText('Looked in your database')).toBeInTheDocument()
    expect(screen.queryByText(/query_database/)).toBeNull()
  })

  it('shows a name a person wrote as it is', () => {
    draw({ type: 'tool', name: 'Sales researcher' })
    expect(screen.getByText('Sales researcher')).toBeInTheDocument()
  })

  it('leaves out a name only the code uses', () => {
    const { container } = draw({ type: 'user', name: 'code_canvas' })
    expect(container).not.toHaveTextContent(/canvas/i)
    expect(screen.getByText('Results')).toBeInTheDocument()
  })
})
