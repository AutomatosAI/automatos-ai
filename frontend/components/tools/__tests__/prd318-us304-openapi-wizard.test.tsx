/**
 * PRD-318 US-304.3 & US-304.4 — 4-step OpenAPI import wizard tests:
 *   - Upload an OpenAPI file (including a 60-operation file) without ever opening Advanced JSON
 *   - Surfaces total count (60) and 20-operation cap before saving
 *   - Labels each operation "only reads" or "changes things"
 *   - Walks File → What agents may do → Sign-in → Agents → Save & Install
 */
import { useState } from 'react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const apiMock = vi.hoisted(() => ({ post: vi.fn() }))

vi.mock('@/lib/api-client', () => ({
  apiClient: { post: (...args: unknown[]) => apiMock.post(...args) },
}))

import { ConnectorPackEditor } from '../connector-pack-editor'
import type { ConnectorConnectionView, InstalledPackView } from '../connector-types'

const CONNECTIONS: ConnectorConnectionView[] = [
  { id: 7, name: 'Acme API Key', driver: 'generic_api', health: 'connected', pack_compatible: true } as ConnectorConnectionView,
  { id: 8, name: 'Acme Basic Auth', driver: 'http_basic_auth', health: 'connected', pack_compatible: true } as ConnectorConnectionView,
]

function Harness({
  onInstall,
  editingPack = null,
  initialPackJson = '',
  starterPackJson,
}: {
  readonly onInstall: (packJson: string, credId: string, agents: string) => void
  readonly editingPack?: InstalledPackView | null
  readonly initialPackJson?: string
  readonly starterPackJson?: string
}) {
  const [packJson, setPackJson] = useState(initialPackJson)
  const [credId, setCredId] = useState('')
  const [agents, setAgents] = useState('')
  return (
    <>
      {starterPackJson ? (
        <button type="button" onClick={() => setPackJson(starterPackJson)}>
          Load Starter Pack
        </button>
      ) : null}
      <ConnectorPackEditor
        connections={CONNECTIONS}
        agents={[{ id: 12, name: 'Ops Bot' }]}
        editingPack={editingPack}
        packJson={packJson}
        selectedCredId={credId}
        agentIdsInput={agents}
        busy={false}
        onPackJsonChange={setPackJson}
        onSelectedCredChange={setCredId}
        onAgentIdsChange={setAgents}
        onInstall={() => onInstall(packJson, credId, agents)}
        onCancel={vi.fn()}
      />
    </>
  )
}

beforeEach(() => {
  apiMock.post.mockReset()
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('PRD-318 US-304 — 4-step OpenAPI wizard', () => {
  it('walks File → Operations (60-op limit notice + read/write badges) → Sign-in → Agents without touching JSON', async () => {
    const ops = Array.from({ length: 60 }, (_, i) => ({
      id: `${i % 2 === 0 ? 'GET' : 'POST'} /v1/items/${i}`,
      name: `op_${i}`,
      method: i % 2 === 0 ? 'GET' : 'POST',
      path: `/v1/items/${i}`,
      description: `Operation ${i}`,
      risk: i % 2 === 0 ? 'read' : 'external_write',
      read_only: i % 2 === 0,
      requires_confirmation: i % 2 !== 0,
      selected: i < 20,
    }))
    const samplePack = { schema: 'automatos-partner-pack/v2', name: 'acmeapi', title: 'Acme API', version: '1.0.0', tools: [] }
    apiMock.post.mockResolvedValue({
      pack_name: 'acmeapi',
      title: 'Acme API',
      version: '1.0.0',
      auth_driver: 'generic_api',
      total_operations: 60,
      limit: 20,
      exceeds_limit: true,
      operations: ops,
      pack: samplePack,
    })

    const onInstall = vi.fn()
    render(<Harness onInstall={onInstall} />)

    // Advanced JSON is collapsed by default for a new connector
    expect(screen.queryByLabelText('Pack JSON')).toBeNull()

    // Step 1: Upload OpenAPI file
    const file = { name: 'acme.yaml', text: async () => 'openapi: 3.0.3\ninfo:\n  title: Acme API\npaths: {}\n' } as unknown as File
    fireEvent.change(screen.getByLabelText('Upload OpenAPI file'), { target: { files: [file] } })

    // Step 2: Operations step shows 60-operation cap notice & read/write badges
    await waitFor(() => expect(screen.getByTestId('openapi-step-operations')).toBeInTheDocument())
    expect(screen.getByTestId('openapi-limit-notice')).toHaveTextContent('60 operations')
    expect(screen.getByTestId('openapi-limit-notice')).toHaveTextContent('limit 20')
    expect(screen.getAllByText('only reads').length).toBeGreaterThan(0)
    expect(screen.getAllByText('changes things').length).toBeGreaterThan(0)

    fireEvent.click(screen.getByRole('button', { name: 'Next: Sign-in' }))

    // Step 3: Sign-in
    await waitFor(() => expect(screen.getByTestId('openapi-step-signin')).toBeInTheDocument())
    fireEvent.change(screen.getByLabelText('Wizard sign-in credential'), { target: { value: '7' } })
    fireEvent.click(screen.getByRole('button', { name: 'Next: Agents' }))

    // Step 4: Agents + Save & Install
    await waitFor(() => expect(screen.getByTestId('openapi-step-agents')).toBeInTheDocument())
    fireEvent.click(screen.getByRole('checkbox', { name: /Ops Bot/i }))
    fireEvent.click(screen.getByRole('button', { name: 'Save & Install API' }))

    expect(onInstall).toHaveBeenCalledTimes(1)
    expect(JSON.parse(onInstall.mock.calls[0][0])).toEqual({ ...samplePack, auth_driver: 'generic_api' })
    expect(onInstall.mock.calls[0][1]).toBe('7')
    expect(onInstall.mock.calls[0][2]).toBe('12')
  })

  it('re-requests preview with selected_operations past index 20, syncs auth_driver on credential pick, and blocks invalid agent tokens', async () => {
    const ops = Array.from({ length: 25 }, (_, i) => ({
      id: `GET /v1/items/${i}`,
      name: `op_${i}`,
      method: 'GET',
      path: `/v1/items/${i}`,
      description: `Operation ${i}`,
      risk: 'read',
      read_only: true,
      requires_confirmation: false,
      selected: i < 20,
    }))
    const initialPack = {
      schema: 'automatos-partner-pack/v2',
      name: 'acmeapi',
      title: 'Acme API',
      version: '1.0.0',
      auth_driver: 'generic_api',
      tools: ops.slice(0, 20).map((o) => ({ name: o.name })),
    }
    const narrowedPack = {
      ...initialPack,
      tools: [{ name: 'op_24' }],
    }
    apiMock.post
      .mockResolvedValueOnce({
        pack_name: 'acmeapi',
        title: 'Acme API',
        version: '1.0.0',
        auth_driver: 'generic_api',
        total_operations: 25,
        limit: 20,
        exceeds_limit: true,
        operations: ops,
        pack: initialPack,
      })
      .mockResolvedValueOnce({
        pack_name: 'acmeapi',
        title: 'Acme API',
        version: '1.0.0',
        auth_driver: 'generic_api',
        total_operations: 25,
        limit: 20,
        exceeds_limit: true,
        operations: ops.map((o, idx) => ({ ...o, selected: idx === 24 || (idx > 0 && idx < 20) })),
        pack: narrowedPack,
      })

    const onInstall = vi.fn()
    render(<Harness onInstall={onInstall} />)

    const file = { name: 'acme.yaml', size: 100, text: async () => 'openapi: 3.0.3\n' } as unknown as File
    fireEvent.change(screen.getByLabelText('Upload OpenAPI file'), { target: { files: [file] } })
    await waitFor(() => expect(screen.getByTestId('openapi-step-operations')).toBeInTheDocument())

    // Uncheck op #0 to free a slot, then pick op #24 (past index 20)
    fireEvent.click(screen.getByRole('checkbox', { name: 'GET /v1/items/0' }))
    fireEvent.click(screen.getByRole('checkbox', { name: 'GET /v1/items/24' }))
    fireEvent.click(screen.getByRole('button', { name: 'Next: Sign-in' }))

    await waitFor(() => expect(screen.getByTestId('openapi-step-signin')).toBeInTheDocument())
    expect(apiMock.post).toHaveBeenNthCalledWith(
      2,
      '/api/partner-packs/import-openapi',
      expect.objectContaining({
        selected_operations: expect.arrayContaining(['GET /v1/items/24']),
      }),
    )

    // Pick http_basic_auth credential -> pack.auth_driver syncs to http_basic_auth
    fireEvent.change(screen.getByLabelText('Wizard sign-in credential'), { target: { value: '8' } })
    fireEvent.click(screen.getByRole('button', { name: 'Next: Agents' }))
    await waitFor(() => expect(screen.getByTestId('openapi-step-agents')).toBeInTheDocument())

    // Invalid agent token disables Save & Install API
    const agentsInput = screen.getByLabelText('Agents that may use this API')
    fireEvent.change(agentsInput, { target: { value: 'abc' } })
    expect(screen.getByRole('button', { name: 'Save & Install API' })).toBeDisabled()

    // Clear invalid token and install
    fireEvent.change(agentsInput, { target: { value: '' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save & Install API' }))

    expect(onInstall).toHaveBeenCalledTimes(1)
    expect(JSON.parse(onInstall.mock.calls[0][0]).auth_driver).toBe('http_basic_auth')
    expect(onInstall.mock.calls[0][1]).toBe('8')
  })

  it('rejects oversized files client-side before calling the server', async () => {
    render(<Harness onInstall={vi.fn()} />)
    const hugeFile = { name: 'huge.json', size: 3 * 1024 * 1024, text: vi.fn() } as unknown as File
    fireEvent.change(screen.getByLabelText('Upload OpenAPI file'), { target: { files: [hugeFile] } })
    expect(await screen.findByText(/exceeds the 2 MB/i)).toBeInTheDocument()
    expect(apiMock.post).not.toHaveBeenCalled()
  })

  it('hides wizard when editingPack is set and resets wizard + opens Advanced JSON when loading a starter pack', async () => {
    const starter = JSON.stringify({ schema: 'automatos-partner-pack/v2', name: 'starter', title: 'Starter', version: '1.0.0', tools: [] })
    const existingPack: InstalledPackView = {
      name: 'starter',
      title: 'Starter',
      version: '1.0.0',
      description: 'Existing pack',
      credential_id: 7,
      agents: [12],
      tools: [],
    }
    const { unmount } = render(<Harness onInstall={vi.fn()} editingPack={existingPack} initialPackJson={starter} />)
    expect(screen.queryByTestId('openapi-import-wizard')).toBeNull()
    expect(screen.getByLabelText('Pack JSON')).toBeInTheDocument()
    unmount()

    render(<Harness onInstall={vi.fn()} starterPackJson={starter} />)
    expect(screen.getByTestId('openapi-import-wizard')).toBeInTheDocument()
    expect(screen.queryByLabelText('Pack JSON')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Load Starter Pack' }))
    await waitFor(() => expect(screen.getByLabelText('Pack JSON')).toBeInTheDocument())
  })
})
