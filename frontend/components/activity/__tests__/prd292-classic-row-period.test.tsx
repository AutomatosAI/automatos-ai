/**
 * PRD-292 §4.9 (US-207) — Classic's row of sections keeps the page's period on the sections it changes (Summary,
 * Activity), so moving between them shows the same window; the other sections' links carry none.
 */
import type { ReactNode } from 'react'
import { describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'

vi.mock('next/link', () => ({
  default: ({ href, children, scroll: _scroll, ...rest }: { href: string; children?: ReactNode; scroll?: boolean }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}))
vi.mock('@/components/command-center/use-section-counts', () => ({ useSectionCounts: () => ({}) }))

import { ClassicSectionRow } from '../classic-section-row'

const hrefs = () => screen.getAllByRole('link').map((link) => link.getAttribute('href'))

describe("Classic's row of sections and the period", () => {
  it('carries a period other than the default to Summary and Activity only', () => {
    render(<ClassicSectionRow current="board" period="30d" />)
    expect(hrefs()).toEqual([
      '/command-center?period=30d',
      '/command-center/board',
      '/command-center/calendar',
      '/command-center/activity?period=30d',
      '/command-center/watchlist',
      '/command-center/questions',
      '/command-center/governance',
    ])
  })

  it('carries no period when it is the default', () => {
    render(<ClassicSectionRow current="summary" period="1d" />)
    expect(hrefs().every((href) => !href?.includes('period='))).toBe(true)
  })
})
