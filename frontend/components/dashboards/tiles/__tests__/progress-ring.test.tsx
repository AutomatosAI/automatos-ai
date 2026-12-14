/**
 * PRD-300, more chart kinds (14 Dec 2026) — a `Progress` drawn as a ring, chosen per tile: the same progress bar to a
 * screen reader as the bar (its three `aria-value` attributes and its name in words), the arc in `primary` on a
 * `secondary` track, full past the target, none at zero; without `ring`, the bar as before; no share, no ring, the
 * sentence why.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { NO_TARGET, perCent } from '@/lib/dashboards/labels'

import { ProgressRing } from '../progress-ring'
import { ProgressView } from '../progress-view'

afterEach(cleanup)

function ariaOf(bar: HTMLElement): readonly (string | null)[] {
  return ['aria-valuemin', 'aria-valuemax', 'aria-valuenow', 'aria-label'].map((name) => bar.getAttribute(name))
}

describe('the ring', () => {
  it('is the same progress bar to a screen reader as the bar', () => {
    render(<ProgressView value={410} of={500} ring targetOnTile={false} showsFigures />)
    const ring = ariaOf(screen.getByRole('progressbar'))
    cleanup()
    render(<ProgressView value={410} of={500} targetOnTile={false} showsFigures />)
    expect(ariaOf(screen.getByRole('progressbar'))).toEqual(ring)
    expect(ring).toEqual(['0', '100', '82', perCent(82)])
  })

  it('draws its arc in primary on a secondary track, and is drawn only with ring', () => {
    const { container } = render(<ProgressView value={410} of={500} ring targetOnTile={false} showsFigures />)
    const [track, arc] = [...container.querySelectorAll('circle')]
    expect(track.getAttribute('stroke')).toBe('hsl(var(--secondary))')
    expect(arc.getAttribute('stroke')).toBe('hsl(var(--primary))')
    expect(screen.getByText('82%')).toBeInTheDocument()
    cleanup()
    const bar = render(<ProgressView value={410} of={500} targetOnTile={false} showsFigures />)
    expect(bar.container.querySelector('circle')).toBeNull()
  })

  it('fills past the target, draws no arc at zero, and says why when there is no share', () => {
    const { container } = render(<ProgressRing share={140} />)
    const arc = container.querySelector('[data-ring-arc]')!
    const [drawn, whole] = (arc.getAttribute('stroke-dasharray') ?? '').split(' ').map(Number)
    expect(drawn).toBeCloseTo(whole)
    expect(screen.getByRole('progressbar')).toHaveAttribute('aria-label', perCent(140))
    cleanup()
    expect(render(<ProgressRing share={0} />).container.querySelector('[data-ring-arc]')).toBeNull()
    cleanup()
    render(<ProgressView value={410} of={undefined} ring targetOnTile={false} showsFigures />)
    expect(screen.getByText(NO_TARGET)).toBeInTheDocument()
    expect(screen.queryByRole('progressbar')).toBeNull()
  })
})
