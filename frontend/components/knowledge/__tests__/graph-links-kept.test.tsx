/** The force renderer writes node objects over a link's two ids: it must get copies, never the caller's links. */
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const drawn = vi.hoisted(() => ({ links: [] as { source: unknown; target: unknown }[] }))
// Does to the links what the real renderer's force simulation does.
vi.mock('next/dynamic', () => ({
  default: () => ({ graphData }: { graphData: { nodes: { id: string }[]; links: { source: unknown; target: unknown }[] } }) => {
    for (const link of graphData.links) {
      link.source = graphData.nodes.find((node) => node.id === link.source) ?? link.source
      link.target = graphData.nodes.find((node) => node.id === link.target) ?? link.target
    }
    drawn.links = graphData.links
    return null
  },
}))

import BusinessGraphVisualization from '../BusinessGraphVisualization'

// jsdom has no layout to observe.
beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('drawing a graph', () => {
  it('leaves the ids on the links it was given', async () => {
    const links = [{ source: 'a', target: 'b', relation: 'uses', confidence: 'high', confidence_score: 1 }]
    const nodes = [{ id: 'a', label: 'A', file_type: 'doc' }, { id: 'b', label: 'B', file_type: 'doc' }]
    await act(async () => { render(<BusinessGraphVisualization graphData={{ nodes, links }} />) })

    await waitFor(() => expect(drawn.links).toHaveLength(1))
    expect(drawn.links[0].source).toMatchObject({ id: 'a' })
    expect(links[0]).toMatchObject({ source: 'a', target: 'b' })
  })
})
