/**
 * A screen draws its dashboard again for reasons of its own, such as each key typed in the "Tell Auto" bar. The live
 * surface is then given a new array of the same messages: what it tells its tiles must stay the same object, or every
 * tile and chart is drawn again for nothing. The page itself is stood in for by one tile that counts how often it is
 * drawn: it has no props, so only a change in what the surface tells it draws it again.
 */
import { cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const drawings = vi.hoisted(() => vi.fn())

vi.mock('@/components/a2ui/page-surface', async () => {
  const { memo } = await import('react')
  const { useSurfaceFacts } = await import('../surface-context')
  const Tile = memo(function Tile() {
    drawings(useSurfaceFacts())
    return null
  })
  return { PageSurface: () => <Tile /> }
})

import { statSample } from '../components-page/sample-components'
import { LiveSurface } from '../live-surface'
import { INERT_TILE } from '../tile-context'
import { NOW } from './tile-fixtures'

beforeEach(() => {
  drawings.mockClear()
})

afterEach(cleanup)

describe('a dashboard drawn again', () => {
  it('draws no tile again for a new array of the same message', () => {
    const message = statSample(NOW)
    const { rerender } = render(<LiveSurface messages={[message]} tile={INERT_TILE} />)
    expect(drawings).toHaveBeenCalledTimes(1)
    rerender(<LiveSurface messages={[message]} tile={INERT_TILE} />)
    rerender(<LiveSurface messages={[message]} tile={INERT_TILE} />)
    expect(drawings).toHaveBeenCalledTimes(1)
  })

  it('draws the tiles again for another message', () => {
    const { rerender } = render(<LiveSurface messages={[statSample(NOW)]} tile={INERT_TILE} />)
    rerender(<LiveSurface messages={[statSample(NOW)]} tile={INERT_TILE} />)
    expect(drawings).toHaveBeenCalledTimes(2)
  })
})
