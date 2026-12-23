import { describe, expect, it, vi, beforeEach } from 'vitest'
import { render, screen, waitFor, fireEvent, within } from '@testing-library/react'

import { CustomConnectorsSection, buildGitHubAppManifest } from '../custom-connectors-section'
import { useCustomConnectors } from '../use-custom-connectors'
import { OPEN } from './open-block'
import { pack } from './tools-world'

const getMock = vi.fn()
const putMock = vi.fn()
const postMock = vi.fn()
const deleteMock = vi.fn()

vi.mock('@/lib/api-client', () => ({
  apiClient: {
    get: (...args: unknown[]) => getMock(...args),
    put: (...args: unknown[]) => putMock(...args),
    post: (...args: unknown[]) => postMock(...args),
    delete: (...args: unknown[]) => deleteMock(...args),
  },
}))

const toastError = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: toastError }) }))

/** The block, open, with its state from the hook the page uses. */
function ConnectorsBlock({ enabled }: { enabled?: boolean | null }) {
  const state = useCustomConnectors(enabled)
  return (
    <CustomConnectorsSection
      state={state}
      opening={OPEN}
      onAddConnector={() => state.setShowEditor(true)}
      onAddConnection={() => state.setShowNewConnection(true)}
    />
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

    render(<ConnectorsBlock />)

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
    const { container } = render(<ConnectorsBlock enabled={false} />)
    await waitFor(() => {
      expect(container.innerHTML).toBe('')
    })
    expect(getMock).not.toHaveBeenCalled()
  })

  it('waits without calling /api/partner-packs while enabled={null} and stays idle when settled to false (#1816)', async () => {
    const { container, rerender } = render(<ConnectorsBlock enabled={null} />)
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

    render(<ConnectorsBlock enabled={true} />)
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Custom connectors' })).toBeTruthy()
    })
    expect(getMock).toHaveBeenCalledWith('/api/partner-packs')
    expect(getMock).toHaveBeenCalledWith('/api/partner-packs/connections')
    expect(getMock).toHaveBeenCalledWith('/api/partner-packs/catalog')
  })

  it('stops after /api/partner-packs 404 without fanning out to /connections or /catalog (#1816)', async () => {
    getMock.mockRejectedValueOnce(new Error('HTTP 404'))
    const { container } = render(<ConnectorsBlock />)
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
    render(<ConnectorsBlock enabled />)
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
