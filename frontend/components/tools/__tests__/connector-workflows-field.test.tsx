import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

import { ConnectorPackEditor } from '../connector-pack-editor'
import { useCustomConnectors } from '../use-custom-connectors'
import { checksOf } from '../connector-workflows-field'
import type { InstalledPackView } from '../connector-types'

const api = vi.hoisted(() => ({ get: vi.fn(), put: vi.fn(), getAgents: vi.fn().mockResolvedValue([]) }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-1', loading: false }) }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }) }))

const pack = (check?: object) => ({
  schema: 'automatos-partner-pack/v2', name: 'tickets', title: 'Tickets', version: '1.0.0', auth_driver: 'generic_api',
  tools: [{ name: 'tickets', description: 'Tickets', operations: [{ name: 'ticket', ...(check && { check }) }] }],
})
const installed = (workflows: boolean, check: object | undefined = { title: 'Read a ticket' }): InstalledPackView => ({
  name: 'tickets', title: 'Tickets', version: '1.0.0', description: '', credential_id: 7, agents: [], tools: [], workflows, pack: pack(check),
})

function Editor({ of }: { of: InstalledPackView }) {
  const state = useCustomConnectors(true)
  return (
    <>
      <button type="button" onClick={() => state.startEdit(of)}>Edit it</button>
      <ConnectorPackEditor
        connections={[]} editingPack={state.editingPack} packJson={state.packJson} selectedCredId={state.selectedCredId}
        agentIdsInput={state.agentIdsInput} workflows={state.workflows} busy={state.busy} onPackJsonChange={state.setPackJson}
        onSelectedCredChange={state.setSelectedCredId} onAgentIdsChange={state.setAgentIdsInput} onWorkflowsChange={state.setWorkflows}
        onInstall={() => void state.handleInstall()} onCancel={state.cancelEditor}
      />
    </>
  )
}

const edit = async (of: InstalledPackView) => {
  render(<QueryClientProvider client={new QueryClient()}><Editor of={of} /></QueryClientProvider>)
  fireEvent.click(await screen.findByText('Edit it'))
}
const box = () => screen.getByRole('checkbox', { name: /Workflows may use this connector/ })

describe('Workflows may use this connector (PRD-320 US-303)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    api.get.mockResolvedValue({ packs: [], starters: [], connections: [] })
    api.put.mockResolvedValue({})
  })

  it('is off until a manager ticks it, says what it opens, and is saved', async () => {
    await edit(installed(false))
    expect(box()).not.toBeChecked()
    expect(box()).toHaveAccessibleDescription(/Anyone who can edit workflows can then use its key for: Read a ticket/)
    fireEvent.click(box())
    fireEvent.click(screen.getByRole('button', { name: 'Save changes' }))
    await waitFor(() => expect(api.put).toHaveBeenCalledWith('/api/partner-packs/tickets', expect.objectContaining({ workflows: true })))
  })

  it('stays on when something else is changed', async () => {
    await edit(installed(true))
    expect(box()).toBeChecked()
    fireEvent.click(screen.getByRole('button', { name: 'Save changes' }))
    await waitFor(() => expect(api.put).toHaveBeenCalledWith('/api/partner-packs/tickets', expect.objectContaining({ workflows: true })))
  })

  it('is not there for a pack that offers workflows nothing', async () => {
    await edit({ ...installed(false), pack: pack() })
    expect(screen.queryByRole('checkbox')).toBeNull()
  })

  it('reads the checks of a pack that is still being typed as none', () => {
    expect(checksOf('{"tools": [')).toEqual([])
    expect(checksOf('null')).toEqual([])
  })
})
