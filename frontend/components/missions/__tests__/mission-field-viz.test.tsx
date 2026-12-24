/**
 * The mission field is read again every few seconds, and its patterns' strengths fade a little each time. A new graph
 * starts its layout again and moves every node, so the graph on screen stays until what it draws has changed.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render } from '@testing-library/react'
import type { ReactNode } from 'react'
import type { FieldPattern } from '@/hooks/use-missions-api'

const drawn = vi.hoisted(() => ({ graphs: [] as unknown[] }))

vi.mock('next/dynamic', () => ({
  default: () => function Graph({ graphData }: { graphData: unknown }) {
    drawn.graphs.push(graphData)
    return null
  },
}))
vi.mock('../../graph', () => ({ GraphView: ({ children }: { children: ReactNode }) => <div>{children}</div> }))
vi.mock('../mission-field-inspector', () => ({ MissionFieldInspector: () => null }))

import { MissionFieldViz } from '../mission-field-viz'

function pattern(id: string, over: Partial<FieldPattern> = {}): FieldPattern {
  return {
    id, key: `finding ${id}`, value: 'some content', agent_id: 1, strength: 1, decayed_strength: 0.9, access_count: 0,
    created_at: '2026-06-01T00:00:00Z', last_accessed: '2026-06-01T00:00:00Z', is_archived: false, ...over,
  }
}

const field = (patterns: FieldPattern[]) => <MissionFieldViz missionId="m-1" patterns={patterns} />
const lastDrawn = () => drawn.graphs[drawn.graphs.length - 1]

beforeEach(() => {
  drawn.graphs = []
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('the mission field graph', () => {
  it('stays as it is when only the strengths, or the order they come in, have changed', () => {
    const { rerender } = render(field([pattern('a'), pattern('b')]))
    const first = lastDrawn()
    expect(first).toBeDefined()

    rerender(field([pattern('b', { decayed_strength: 0.89 }), pattern('a', { decayed_strength: 0.88 })]))

    expect(lastDrawn()).toBe(first)
  })

  it.each([
    ['a pattern came', [pattern('a'), pattern('b'), pattern('c')]],
    ['one was archived', [pattern('a'), pattern('b', { is_archived: true })]],
    ['one is another agent\'s', [pattern('a'), pattern('b', { agent_id: 2 })]],
    ['one has another name', [pattern('a'), pattern('b', { key: 'renamed' })]],
  ])('is built again when %s', (_what, next) => {
    const { rerender } = render(field([pattern('a'), pattern('b')]))
    const first = lastDrawn()

    rerender(field(next))

    expect(lastDrawn()).not.toBe(first)
  })
})
