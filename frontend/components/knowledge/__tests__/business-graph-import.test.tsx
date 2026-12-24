/**
 * Importing a graph.json on the Knowledge Graph panel sends it through apiClient, reads the graph on screen again,
 * and shows the server's reason when the file is refused.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ getWorkspaceFileContent: vi.fn(), importBusinessGraph: vi.fn(), buildBusinessGraph: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'workspace-1' }) }))
// The graph drawings need a canvas; the panel under test has no graph yet.
vi.mock('../BusinessGraphVisualization', () => ({ default: () => null }))
vi.mock('../KnowledgeGraphExplorer', () => ({ KnowledgeGraphExplorer: () => null }))
vi.mock('@/components/graph', () => ({
  GraphView: () => null,
  GraphLegend: () => null,
  useGraphPrefs: () => [PREFS, vi.fn()],
  colorForType: () => '#000000',
}))

import { BusinessGraphPanel } from '../BusinessGraphPanel'

const PREFS = { colorMode: 'community', legendCollapsed: false, hiddenTypes: [], hiddenRelations: [] }
const GRAPH = new File(['{}'], 'graph.json', { type: 'application/json' })

async function chooseGraph() {
  const client = new QueryClient({ logger: { log: () => {}, warn: () => {}, error: () => {} } })
  const reread = vi.spyOn(client, 'invalidateQueries')
  const { container } = render(<QueryClientProvider client={client}><BusinessGraphPanel /></QueryClientProvider>)
  await screen.findByText('No knowledge graph yet')
  await act(async () => {
    fireEvent.change(container.querySelector('input[type="file"]') as HTMLInputElement, { target: { files: [GRAPH] } })
  })
  return reread
}

beforeEach(() => {
  api.getWorkspaceFileContent.mockReset().mockRejectedValue(new Error('Not found'))
  api.importBusinessGraph.mockReset().mockResolvedValue({ status: 'imported' })
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('importing a graph', () => {
  it('sends the chosen file through apiClient and reads the graph again', async () => {
    const reread = await chooseGraph()

    expect(api.importBusinessGraph).toHaveBeenCalledWith(GRAPH, false)
    expect(reread).toHaveBeenCalledWith({ queryKey: ['business-graph'] })
  })

  it("shows the server's reason when the file is refused, and reads nothing again", async () => {
    api.importBusinessGraph.mockRejectedValue(new Error('File too large (max 50MB)'))

    const reread = await chooseGraph()

    expect(screen.getByText('File too large (max 50MB)')).toBeInTheDocument()
    expect(reread).not.toHaveBeenCalled()
  })
})
