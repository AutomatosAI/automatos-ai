/** What a view, a type or a file choice draws of a code graph. */
import { describe, expect, it } from 'vitest'

import {
  UNMEASURED_COLOR, clusterColors, flowOf, heatmapColor, indexedFiles, nodeColors, withFileHighlighted,
  type ArchitectureData, type CallGraph,
} from '../code-graph-flow'

const node = (id: number, name: string, level: number, type = 'function') => (
  { id: String(id), symbol: `${name}.py::${name}`, name, type, file: `src/${name}.py`, line: id * 10, level }
)

const GRAPH: CallGraph = {
  root_symbol: 'run',
  direction: 'outgoing',
  nodes: [node(1, 'run', 0), node(2, 'load', 1), node(3, 'Base', 1, 'class')],
  // The symbol asked for by its short name is written with that name in its own edges.
  edges: [
    { from: 'run', to: 'load.py::load', type: 'calls' },
    { from: 'run', to: 'load.py::load', type: 'calls' },
    { from: 'run', to: 'Base.py::Base', type: 'extends' },
  ],
}

const ARCH: ArchitectureData = {
  communities: [
    { cluster_id: 1, size: 2, files: [], members: [
      { id: 1, name: 'run', type: 'function', file: 'src/run.py' }, { id: 9, name: 'load', type: 'function', file: 'src/other.py' },
    ] },
    { cluster_id: 2, size: 1, files: [], members: [{ id: 2, name: 'load', type: 'function', file: 'src/load.py' }] },
  ],
  hotspots: [{ id: 2, name: 'load', file: 'src/load.py', fan_out: 8, betweenness: 0.5 }],
  cycles: [['run.py::run', 'load.py::load']],
  metrics: { fan_out: { mean: 1, max: 8 } },
  modularity_score: 0.4,
}

const colours = (graph: CallGraph, view: 'default' | 'clusters' | 'heatmap') =>
  flowOf(graph, ARCH, view, 'all').nodes.map((drawn) => drawn.style?.background)

describe('the code graph drawing', () => {
  it('colours the heatmap by how many symbols each one leads to', () => {
    expect(colours(GRAPH, 'heatmap')).toEqual([heatmapColor(2, 8), heatmapColor(8, 8), heatmapColor(0, 8)])
    expect(new Set(colours(GRAPH, 'heatmap')).size).toBe(3)
  })

  it('does not call a symbol simple when only the links into it were read', () => {
    expect(colours({ ...GRAPH, direction: 'incoming' }, 'heatmap')).toEqual([UNMEASURED_COLOR, heatmapColor(8, 8), UNMEASURED_COLOR])
  })

  it('colours by cluster by the symbol, not by its name, and by type otherwise', () => {
    expect(colours(GRAPH, 'clusters')).toEqual([clusterColors[1], clusterColors[2], nodeColors.class])
    expect(colours(GRAPH, 'default')).toEqual([nodeColors.function, nodeColors.function, nodeColors.class])
  })

  it('draws each link once, from the symbol asked for, and marks a cycle', () => {
    const { edges } = flowOf(GRAPH, ARCH, 'default', 'all')
    expect(edges.map(({ source, target, label }) => [source, target, label])).toEqual([
      ['run.py::run', 'load.py::load', 'calls (cycle)'],
      ['run.py::run', 'Base.py::Base', 'extends'],
    ])
  })

  it('shows only the links of the type chosen, and what they join', () => {
    const { nodes, edges } = flowOf(GRAPH, ARCH, 'default', 'extends')
    expect(edges.map((edge) => edge.target)).toEqual(['Base.py::Base'])
    expect(nodes.map((drawn) => drawn.data.name)).toEqual(['run', 'Base'])
    expect(flowOf(GRAPH, ARCH, 'default', 'imports').nodes.map((drawn) => drawn.data.name)).toEqual(['run'])
  })

  it('lists a symbol once when the graph leads back to it', () => {
    const back = { ...GRAPH, nodes: [...GRAPH.nodes, { ...GRAPH.nodes[0], level: 2 }] }
    expect(flowOf(back, undefined, 'default', 'all').nodes.map((drawn) => drawn.id)).toEqual(GRAPH.nodes.map(({ symbol }) => symbol))
  })

  it('highlights the symbols of the file picked, and no others', () => {
    const { nodes } = flowOf(GRAPH, ARCH, 'default', 'all')
    const glowing = withFileHighlighted(nodes, 'src/load.py').filter((drawn) => drawn.style?.boxShadow)
    expect(glowing.map((drawn) => drawn.data.name)).toEqual(['load'])
    expect(withFileHighlighted(nodes, null)).toBe(nodes)
  })

  it('lists the analysed files with their symbols', () => {
    expect(indexedFiles(ARCH)).toEqual([
      { file_path: 'src/load.py', symbol_count: 1 }, { file_path: 'src/other.py', symbol_count: 1 }, { file_path: 'src/run.py', symbol_count: 1 },
    ])
    expect(indexedFiles(undefined)).toEqual([])
  })
})
