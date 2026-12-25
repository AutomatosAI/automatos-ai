import { describe, expect, it, vi, beforeEach } from 'vitest'
import { screen, waitFor, fireEvent, within } from '@testing-library/react'

import { CustomConnectorsSection, buildGitHubAppManifest } from '../custom-connectors-section'
import { useCustomConnectors } from '../use-custom-connectors'
import { drawWithQueries } from './draw-with-queries'
import { OPEN } from './open-block'
import { pack } from './tools-world'

const getMock = vi.fn()
const putMock = vi.fn()
const postMock = vi.fn()
const patchMock = vi.fn()
const deleteMock = vi.fn()
const getAgentsMock = vi.fn().mockResolvedValue([])

vi.mock('@/lib/api-client', () => ({
  apiClient: {
    get: (...args: unknown[]) => getMock(...args),
    put: (...args: unknown[]) => putMock(...args),
    post: (...args: unknown[]) => postMock(...args),
    patch: (...args: unknown[]) => patchMock(...args),
    delete: (...args: unknown[]) => deleteMock(...args),
    getAgents: () => getAgentsMock(),
  },
}))

vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-1', loading: false, error: null }) }))

const toastError = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: toastError }) }))

/** The block, open, with its state from the hook the page uses. */
function ConnectorsBlock({ enabled, showAdd }: { enabled?: boolean | null; showAdd?: boolean }) {
  const state = useCustomConnectors(enabled)
  return (
    <>
      {showAdd && state.available === true && (
        <button type="button" onClick={state.openAddForm}>Open add connector</button>
      )}
      <CustomConnectorsSection
        state={state}
        opening={OPEN}
        onAddConnector={state.openAddForm}
        onAddConnection={() => state.setShowNewConnection(true)}
      />
    </>
  )
}

describe('CustomConnectorsSection (PRD-295 S1.3)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it('builds a GitHub App manifest with PDLC permissions and never workflows', () => {
    const manifest = JSON.parse(buildGitHubAppManifest('https://app.example.test'))
    expect(manifest.public).toBe(false)
    expect(manifest.default_permissions.contents).toBe('write')
    expect(manifest.default_permissions.workflows).toBeUndefined()
  })

  it('renders connections with 4-state health, installed packs, and runs a read-only dry-run', async () => {
    getMock.mockImplementation((url: string) => {
      if (url === '/api/partner-packs') {
        return Promise.resolve({
          packs: [
            {
              name: 'githubpdlc',
              title: 'GitHub PDLC',
              version: '1.0.0',
              schema: 'automatos-partner-pack/v2',
              auth_driver: 'github_app',
              description: 'GitHub PDLC pack',
              credential_id: 12,
              agents: [1],
              tools: [
                {
                  name: 'githubpdlc_issues',
                  description: 'Issues',
                  operations: ['list_issues'],
                },
              ],
              operation_details: [
                {
                  tool: 'issues',
                  name: 'list_issues',
                  method: 'GET',
                  path: '/repos/{owner}/{repo}/issues',
                  risk: 'read',
                  requires_confirmation: false,
                },
              ],
            },
          ],
        })
      }
      if (url === '/api/partner-packs/connections') {
        return Promise.resolve({
          connections: [
            { id: 12, name: 'Repo App', driver: 'github_app', driver_label: 'GitHub App', health: 'connected' },
            { id: 13, name: 'Linear OAuth', driver: 'oauth2_app_connection', driver_label: 'OAuth 2.0', health: 'expired' },
            { id: 14, name: 'Broken API', driver: 'generic_api', driver_label: 'Generic API', health: 'failed' },
          ],
        })
      }
      return Promise.resolve({ starters: [] })
    })
    postMock.mockResolvedValue({
      fenced_preview: '[BEGIN UNTRUSTED EXTERNAL DATA source=partner:githubpdlc]',
    })

    drawWithQueries(<ConnectorsBlock />)

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Custom connectors' })).toBeTruthy()
    })
    const repoLink = screen.getByRole('link', { name: 'Repo App' })
    expect(repoLink.getAttribute('href')).toBe('/settings/credentials?open=12')
    expect(screen.getByText('Connected')).toBeTruthy()
    expect(screen.getByText('Expired')).toBeTruthy()
    expect(screen.getByText('Failed')).toBeTruthy()
    expect(screen.getByText('GitHub PDLC')).toBeTruthy()

    fireEvent.click(screen.getByText('Dry-run Read'))
    await waitFor(() => {
      expect(postMock).toHaveBeenCalledWith('/api/partner-packs/githubpdlc/dry-run', {
        tool: 'issues',
        operation: 'list_issues',
        arguments: {},
      })
      expect(screen.getByText(/BEGIN UNTRUSTED EXTERNAL DATA/)).toBeTruthy()
    })
  })

  it('makes zero /api/partner-packs calls when enabled={false} (#1816)', async () => {
    const { container } = drawWithQueries(<ConnectorsBlock enabled={false} />)
    await waitFor(() => {
      expect(container.innerHTML).toBe('')
    })
    expect(getMock).not.toHaveBeenCalled()
  })

  it('waits without calling /api/partner-packs while enabled={null} and stays idle when settled to false (#1816)', async () => {
    const { container, rerender } = drawWithQueries(<ConnectorsBlock enabled={null} />)
    expect(getMock).not.toHaveBeenCalled()
    expect(container.innerHTML).toBe('')

    rerender(<ConnectorsBlock enabled={false} />)
    await waitFor(() => {
      expect(container.innerHTML).toBe('')
    })
    expect(getMock).not.toHaveBeenCalled()
  })

  it('fetches partner-packs, connections, and catalog in parallel when enabled={true} (#1816)', async () => {
    getMock.mockImplementation((url: string) => {
      if (url === '/api/partner-packs') return Promise.resolve({ packs: [] })
      if (url === '/api/partner-packs/connections') return Promise.resolve({ connections: [] })
      return Promise.resolve({ starters: [] })
    })

    drawWithQueries(<ConnectorsBlock enabled={true} />)
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Custom connectors' })).toBeTruthy()
    })
    expect(getMock).toHaveBeenCalledWith('/api/partner-packs')
    expect(getMock).toHaveBeenCalledWith('/api/partner-packs/connections')
    expect(getMock).toHaveBeenCalledWith('/api/partner-packs/catalog')
  })

  it('stops after /api/partner-packs 404 without fanning out to /connections or /catalog (#1816)', async () => {
    getMock.mockRejectedValueOnce(new Error('HTTP 404'))
    const { container } = drawWithQueries(<ConnectorsBlock />)
    await waitFor(() => {
      expect(getMock).toHaveBeenCalledTimes(1)
    })
    expect(getMock).toHaveBeenCalledWith('/api/partner-packs')
    expect(container.innerHTML).toBe('')
  })
})

describe('Remove asks first (PRD-315 8.5)', () => {
  let packs = [pack()]

  beforeEach(() => {
    vi.clearAllMocks()
    packs = [pack()]
    getMock.mockImplementation((url: string) => {
      if (url === '/api/partner-packs') return Promise.resolve({ packs })
      if (url === '/api/partner-packs/connections') return Promise.resolve({ connections: [] })
      return Promise.resolve({ starters: [] })
    })
  })

  async function askToRemove(): Promise<HTMLElement> {
    drawWithQueries(<ConnectorsBlock enabled showAdd />)
    fireEvent.click(await screen.findByRole('button', { name: 'Remove orders' }))
    return screen.findByRole('alertdialog', { name: 'Remove the connector Orders?' })
  }

  it('Cancel removes nothing', async () => {
    const question = await askToRemove()
    expect(question).toHaveTextContent('The connection it signs in with is kept.')
    fireEvent.click(within(question).getByRole('button', { name: 'Cancel' }))

    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(deleteMock).not.toHaveBeenCalled()
  })

  it('removes the connector once confirmed, reads the list again and says so', async () => {
    deleteMock.mockResolvedValue({ removed: 'orders' })
    const question = await askToRemove()
    packs = []
    fireEvent.click(within(question).getByRole('button', { name: 'Remove' }))

    await waitFor(() => expect(deleteMock).toHaveBeenCalledWith('/api/partner-packs/orders'))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(screen.getByRole('status')).toHaveTextContent('Removed custom connector "orders".')
    expect(screen.queryByRole('button', { name: 'Remove orders' })).toBeNull()
  })

  it('stays open and says why when the server refuses', async () => {
    deleteMock.mockRejectedValue(new Error('No pack of that name is installed in this workspace.'))
    const question = await askToRemove()
    fireEvent.click(within(question).getByRole('button', { name: 'Remove' }))

    await waitFor(() => expect(toastError).toHaveBeenCalledWith('No pack of that name is installed in this workspace.'))
    await waitFor(() => expect(within(question).getByRole('button', { name: 'Remove' })).toBeEnabled())
    expect(screen.getByRole('alertdialog')).toBeTruthy()
  })
})

describe('PRD-318 US-102: edit, tick list, not reaching, missing connection, module connectors', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    getAgentsMock.mockResolvedValue([
      { id: 1, name: 'Writer' },
      { id: 2, name: 'Ops' },
    ])
  })

  it('shows Not reaching, Edit with Save-will-add preview and tick list, No connection + Choose, and module badge with no Remove', async () => {
    const legacyPack = {
      name: 'acmeapi',
      title: 'Acme API',
      version: '1.0.0',
      schema: 'automatos-partner-pack/v2',
      auth_driver: 'generic_api',
      description: 'Acme',
      credential_id: null,
      credential_name: null,
      credential_missing: true,
      agents: [1],
      agent_details: [{ id: 1, name: 'Writer', reaching: false }],
      not_reaching_agents: [{ id: 1, name: 'Writer' }],
      pack: { schema: 'automatos-partner-pack/v2', name: 'acmeapi', title: 'Acme API', version: '1.0.0', auth_driver: 'generic_api', tools: [] },
      tools: [{ name: 'acmeapi_orders', description: 'Orders', operations: ['list_orders'] }],
    }
    const modulePack = {
      name: 'warroomapi',
      title: 'War Room API',
      version: '1.0.0',
      schema: 'automatos-partner-pack/v2',
      auth_driver: 'generic_api',
      description: 'War Room',
      credential_id: 12,
      credential_name: 'Repo App',
      credential_missing: false,
      module_id: 'war_room',
      module_name: 'War Room',
      agents: [],
      agent_details: [],
      not_reaching_agents: [],
      tools: [{ name: 'warroomapi_incidents', description: 'Incidents', operations: ['list'] }],
    }
    getMock.mockImplementation((url: string) => {
      if (url === '/api/partner-packs') return Promise.resolve({ packs: [legacyPack, modulePack] })
      if (url === '/api/partner-packs/connections') {
        return Promise.resolve({
          connections: [
            { id: 12, name: 'Repo App', driver: 'generic_api', driver_label: 'Generic API', health: 'connected' },
            { id: 13, name: 'Disabled Generic', driver: 'generic_api', driver_label: 'Generic API', health: 'disabled' },
            { id: 14, name: 'Other Driver', driver: 'http_basic_auth', driver_label: 'Basic', health: 'connected' },
          ],
        })
      }
      return Promise.resolve({ starters: [] })
    })
    patchMock
      .mockRejectedValueOnce(new Error('Credential rejected'))
      .mockResolvedValueOnce({ ...legacyPack, credential_id: 12, credential_name: 'Repo App', credential_missing: false })
    putMock.mockResolvedValue({ ...legacyPack, credential_id: 12, not_reaching_agents: [] })

    drawWithQueries(<ConnectorsBlock enabled showAdd />)

    expect(await screen.findByTestId('not-reaching-acmeapi')).toHaveTextContent('Not reaching: Writer')
    expect(screen.getByText('No connection')).toBeTruthy()
    expect(screen.getByText(/From the module War Room/)).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Remove warroomapi' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Edit warroomapi' })).toBeNull()

    // Choose connection inline filters to active + matching auth_driver only, stays open on error, closes on success
    fireEvent.click(screen.getByRole('button', { name: 'Choose' }))
    const picker = screen.getByLabelText('Choose connection for acmeapi') as HTMLSelectElement
    const optionTexts = Array.from(picker.options).map((o) => o.text)
    expect(optionTexts).toContain('Repo App (generic_api)')
    expect(optionTexts).not.toContain('Disabled Generic (generic_api)')
    expect(optionTexts).not.toContain('Other Driver (http_basic_auth)')

    fireEvent.change(picker, { target: { value: '12' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(patchMock).toHaveBeenCalledTimes(1))
    // Picker stayed open after failed PATCH!
    expect(screen.getByLabelText('Choose connection for acmeapi')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => {
      expect(patchMock).toHaveBeenCalledTimes(2)
      expect(patchMock).toHaveBeenLastCalledWith('/api/partner-packs/acmeapi/credential', { credential_id: 12 })
    })
    await waitFor(() => expect(screen.queryByLabelText('Choose connection for acmeapi')).toBeNull())

    // Edit opens pre-filled with tick list, Save-will-grant notice, invalid-token block, and Cancel resets draft
    expect(getAgentsMock).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Edit acmeapi' }))
    const editor = await screen.findByTestId('connector-pack-editor')
    expect(within(editor).getByTestId('connector-save-will-add')).toHaveTextContent('Save will grant this connector to: Writer.')
    const opsBox = await within(editor).findByRole('checkbox', { name: 'Ops (#2)' })
    fireEvent.click(opsBox)
    expect(within(editor).getByTestId('connector-save-will-add')).toHaveTextContent('Save will grant this connector to: Writer, Ops.')

    // Invalid non-numeric token shows inline alert and disables Save (US-102.2)
    fireEvent.change(within(editor).getByPlaceholderText('Type agent IDs, e.g. 12, 34'), { target: { value: '1, oops' } })
    expect(within(editor).getByRole('alert')).toHaveTextContent('oops')
    expect(within(editor).getByRole('button', { name: 'Save changes' })).toBeDisabled()

    // Cancel clears draft; opening Add connector starts clean (not stuck in Edit mode)
    fireEvent.click(within(editor).getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByTestId('connector-pack-editor')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Open add connector' }))
    const freshEditor = await screen.findByTestId('connector-pack-editor')
    expect(within(freshEditor).queryByText(/Editing connector:/)).toBeNull()
    fireEvent.click(within(freshEditor).getByRole('button', { name: /Advanced: Pack JSON/i }))
    expect(within(freshEditor).getByLabelText('Pack JSON')).toHaveValue('')
  })
})
