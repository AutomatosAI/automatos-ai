/**
 * PRD-300, more chart kinds (14 Dec 2026) — a funnel draws its stages largest first, each as wide as its share of the
 * first stage, its name, value and share in text, the first stage darkest on `chart-1` and lighter down the funnel.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { ordinalStep } from '../chart-colours'
import { funnelStages } from '../chart-folds'
import { FunnelChart } from '../chart-funnel'

const VISITS = [{ label: 'Shoppers', points: [{ x: 'Paid', y: 120 }, { x: 'Visited', y: 1000 }, { x: 'Basket', y: 400 }] }]

afterEach(cleanup)

describe('a funnel', () => {
  it('draws its stages largest first, each with its value and share of the first', () => {
    const { container } = render(<FunnelChart stages={funnelStages(VISITS).stages} />)
    expect([...container.querySelectorAll('li')].map((row) => row.textContent)).toEqual(['Visited1,000100%', 'Basket40040%', 'Paid12012%'])
    expect(screen.getByText('Visited')).toBeInTheDocument()
  })

  it('draws each stage as wide as its share of the first, darkest first', () => {
    const { container } = render(<FunnelChart stages={funnelStages(VISITS).stages} />)
    const bars = [...container.querySelectorAll<HTMLElement>('li span.block')]
    expect(bars.map((bar) => bar.style.width)).toEqual(['100%', '40%', '12%'])
    expect(bars.map((bar) => bar.style.background)).toEqual([0, 1, 2].map((index) => ordinalStep(index, 3)))
    expect(ordinalStep(0, 3)).toBe('hsl(var(--chart-1) / 1)')
    expect(ordinalStep(2, 3)).toBe('hsl(var(--chart-1) / 0.45)')
  })
})
