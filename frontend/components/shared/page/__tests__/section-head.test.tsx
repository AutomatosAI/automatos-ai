/**
 * PRD-293 US-401 — a section's head: the group as a small eyebrow, the section's name as the page heading, one
 * line on what it is for, at most one action, and the read-only line above them when the caller gives it.
 */
import { cleanup, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { ReadOnlyLine } from '../read-only-line'
import { SectionHead } from '../section-head'

afterEach(cleanup)

describe('SectionHead', () => {
  it('draws the eyebrow, the name as the page heading and the line on what it is for', () => {
    render(<SectionHead eyebrow="Workspace" title="Auto" lede="How Auto answers in this workspace." />)
    const head = screen.getByTestId('section-head')
    expect(within(head).getByText('Workspace')).toHaveClass('uppercase')
    expect(within(head).getByRole('heading', { level: 1, name: 'Auto' })).toBeInTheDocument()
    expect(within(head).getByText('How Auto answers in this workspace.')).toBeInTheDocument()
    expect(screen.queryByTestId('section-head-action')).toBeNull()
  })

  it('draws its one action on the right, under its own test id', () => {
    render(
      <SectionHead eyebrow="Workspace" title="Channels" lede="Where Auto can be reached."
        action={<button type="button">Add channel</button>} testId="channels-head" />,
    )
    const action = screen.getByTestId('channels-head-action')
    expect(within(action).getAllByRole('button')).toHaveLength(1)
    expect(within(action).getByRole('button', { name: 'Add channel' })).toBeInTheDocument()
  })

  it('draws the notice above the eyebrow and merges its classes', () => {
    render(<SectionHead eyebrow="Workspace" title="Auto" lede="x" notice={<ReadOnlyLine />} className="px-10" />)
    const head = screen.getByTestId('section-head')
    expect(head.firstElementChild).toBe(screen.getByTestId('read-only-line'))
    expect(head).toHaveClass('px-10')
    expect(head).not.toHaveClass('px-8')
  })
})
