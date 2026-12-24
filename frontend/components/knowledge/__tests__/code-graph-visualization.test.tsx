/** The code graph asks for the analysis once, and its controls change what is drawn without asking again. */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ codegraphGetArchitecture: vi.fn(), codegraphGetCallGraph: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('reactflow/dist/style.css', () => ({}))
// The canvas measures its box, which jsdom has none of: each node is a button here.
vi.mock('reactflow', async () => {
  const { useState } = await import('react')
  type Drawn = { id: string; data: { label: ReactNode; name: string }; style?: { boxShadow?: string } }
  const useItems = (start: unknown[]) => {
    const [items, setItems] = useState(start)
    return [items, setItems, () => {}]
  }
  return {
    default: ({ nodes, onNodeClick }: { nodes: Drawn[]; onNodeClick: (event: unknown, node: Drawn) => void }) => (
      <>{nodes.map((node) => (
        <button key={node.id} type="button" data-glows={Boolean(node.style?.boxShadow)} onClick={(event) => onNodeClick(event, node)}>
          {`node ${node.data.name}`}
        </button>
      ))}</>
    ),
    Background: () => null, Controls: () => null, MiniMap: () => null, Panel: () => null,
    useNodesState: useItems, useEdgesState: useItems, MarkerType: { ArrowClosed: 'arrowclosed' },
  }
})

import { CodeGraphVisualization } from '../CodeGraphVisualization'

const ARCH = {
  communities: [{ cluster_id: 0, size: 1, files: [], members: [{ id: 2, name: 'load', type: 'function', file: 'src/load.py' }] }],
  hotspots: [], cycles: [], metrics: { fan_out: { mean: 1, max: 1 } }, modularity_score: 0,
}
const GRAPH = {
  root_symbol: 'run', direction: 'outgoing',
  nodes: [
    { id: '1', symbol: 'run.py::run', name: 'run', type: 'function', file: 'src/run.py', line: 3, level: 0 },
    { id: '2', symbol: 'load.py::load', name: 'load', type: 'function', file: 'src/load.py', line: 7, level: 1 },
  ],
  edges: [{ from: 'run', to: 'load.py::load', type: 'calls' }],
}

async function draw() {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <CodeGraphVisualization project="repo" projectId={5} />
    </QueryClientProvider>,
  )
  fireEvent.change(screen.getByPlaceholderText(/Enter symbol name/), { target: { value: 'run' } })
  fireEvent.click(screen.getByRole('button', { name: 'Visualize' }))
  await screen.findByRole('button', { name: 'node load' })
}

beforeEach(() => {
  api.codegraphGetArchitecture.mockReset().mockResolvedValue(ARCH)
  api.codegraphGetCallGraph.mockReset().mockResolvedValue(GRAPH)
})
afterEach(cleanup)

describe('the code graph', () => {
  it('reads the analysis once for its views and its file tree', async () => {
    await draw()
    fireEvent.click(await screen.findByRole('button', { name: 'Show file tree' }))
    expect(screen.getByText('src/load.py')).toBeInTheDocument()
    fireEvent.click(screen.getByTitle('Heatmap by complexity (green=low, red=high)'))
    expect(api.codegraphGetArchitecture.mock.calls).toEqual([[5]])
    expect(api.codegraphGetCallGraph).toHaveBeenCalledTimes(1)
  })

  it('highlights the symbols of the file clicked in the tree', async () => {
    await draw()
    fireEvent.click(await screen.findByRole('button', { name: 'Show file tree' }))
    fireEvent.click(screen.getByText('src/load.py'))
    expect(screen.getByRole('button', { name: 'node load' })).toHaveAttribute('data-glows', 'true')
    expect(screen.getByRole('button', { name: 'node run' })).toHaveAttribute('data-glows', 'false')
  })

  it('keeps only the links of the type chosen', async () => {
    await draw()
    fireEvent.change(screen.getByRole('combobox', { name: 'Type' }), { target: { value: 'extends' } })
    await waitFor(() => expect(screen.queryByRole('button', { name: 'node load' })).toBeNull())
    expect(screen.getByRole('button', { name: 'node run' })).toBeInTheDocument()
  })

  it('shows a symbol’s name, file and line when it is clicked', async () => {
    await draw()
    fireEvent.click(screen.getByRole('button', { name: 'node load' }))
    expect(screen.getByText('load')).toBeInTheDocument()
    expect(screen.getByText('src/load.py')).toBeInTheDocument()
    expect(screen.getByText('Line 7')).toBeInTheDocument()
  })
})
