import { describe, expect, it, vi, beforeEach } from 'vitest'
import { screen, waitFor, fireEvent, within } from '@testing-library/react'

import { McpConnectorsSection, type McpServerView } from '../mcp-connectors-section'
import { ADD_SERVER, NO_SERVERS, SERVERS_LINE } from '../developer-copy'
import { parseAgentIdsInput } from '../mcp-connector-types'
import { useMcpConnectors } from '../use-mcp-connectors'
import { drawWithQueries } from './draw-with-queries'
import { OPEN, PAGE_ADD } from './open-block'

const getMock = vi.fn()
const putMock = vi.fn()
const postMock = vi.fn()
const deleteMock = vi.fn()
const getAgentsMock = vi.fn()

vi.mock('@/lib/theme-host/api', async (actual) => ({ ...(await actual<object>()), useStepUp: <T,>(action: T): T => action }))
vi.mock('@/lib/api-client', () => ({
  apiClient: {
    get: (...args: unknown[]) => getMock(...args),
    put: (...args: unknown[]) => putMock(...args),
    post: (...args: unknown[]) => postMock(...args),
    delete: (...args: unknown[]) => deleteMock(...args),
    getAgents: (...args: unknown[]) => getAgentsMock(...args),
  },
}))

vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-1', loading: false, error: null }) }))

const toastError = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: toastError }) }))

/** The block, open, with its state from the hook the page uses, and a button for the page's Add. */
function McpBlock() {
  const state = useMcpConnectors()
  return (
    <>
      <button type="button" onClick={state.openAddForm}>{PAGE_ADD}</button>
      <McpConnectorsSection state={state} opening={OPEN} onAdd={state.openAddForm} />
    </>
  )
}

describe('McpConnectorsSection (PRD-295 S2.2)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    getAgentsMock.mockResolvedValue([])
  })

  it('lists registered MCP servers with strict risk labels and refreshes schemas', async () => {
    getMock.mockResolvedValue({
      servers: [
        {
          name: 'githubmcp',
          display_name: 'GitHub MCP',
          endpoint_url: 'https://mcp.corp.internal/mcp',
          credential_id: 4,
          allow_tools: ['list_issues'],
          max_tools: 30,
          trust_read_only_hints: false,
          read_only_tools: ['list_issues'],
          agents: [1],
          discovered_tool_count: 2,
          effective_tool_count: 1,
          tools: [
            {
              name: 'list_issues',
              full_name: 'mcp_githubmcp_list_issues',
              description: 'List issues',
              permission_level: 'read',
              requires_confirmation: false,
              allowed: true,
              marked_read_only: true,
            },
            {
              name: 'merge_pull_request',
              full_name: 'mcp_githubmcp_merge_pull_request',
              description: 'Merge PR',
              permission_level: 'external_write',
              requires_confirmation: true,
              allowed: false,
              marked_read_only: false,
            },
          ],
        },
      ],
    })
    postMock.mockResolvedValue({ discovered_tool_count: 2 })

    drawWithQueries(<McpBlock />)

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'MCP servers' })).toBeTruthy()
    })
    expect(screen.getByText(SERVERS_LINE)).toBeTruthy()
    expect(screen.getByText('GitHub MCP')).toBeTruthy()
    expect(screen.getByText('list_issues (read)')).toBeTruthy()
    expect(screen.getByText('list_issues (read)').getAttribute('title')).toMatch(/Only reads/)
    expect(screen.getByText('merge_pull_request (external_write)').getAttribute('title')).toBeNull()
    expect(screen.getByText('merge_pull_request (external_write)')).toBeTruthy()

    fireEvent.click(screen.getByText('Refresh Schemas'))
    await waitFor(() => {
      expect(postMock).toHaveBeenCalledWith('/api/mcp-connectors/githubmcp/refresh', {})
      expect(screen.getByText(/icons stripped/)).toBeTruthy()
    })
  })

  it('lets an admin mark pinned tools "Only reads" and sends only pinned ones', async () => {
    getMock.mockResolvedValue({ servers: [] })
    putMock.mockResolvedValue({})

    drawWithQueries(<McpBlock />)
    expect(await screen.findByText(NO_SERVERS)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: ADD_SERVER }))
    fireEvent.change(screen.getByPlaceholderText('e.g. githubmcp'), { target: { value: 'wger' } })
    fireEvent.change(screen.getByPlaceholderText('https://mcp.internal.corp/mcp'), {
      target: { value: 'https://wger.example.test/mcp' },
    })
    const pinned = screen.getByPlaceholderText('list_issues, get_pull_request')
    fireEvent.change(pinned, { target: { value: 'search_exercises, log_workout, get_exercise' } })

    expect(screen.getByText(/runs without asking a person first/)).toBeTruthy()
    fireEvent.click(screen.getByLabelText('search_exercises: Only reads'))
    fireEvent.click(screen.getByLabelText('get_exercise: Only reads'))
    expect(screen.getByLabelText('log_workout: Only reads')).not.toBeChecked()

    // Unpinning a ticked tool drops its tick from what is sent.
    fireEvent.change(pinned, { target: { value: 'search_exercises, log_workout' } })
    fireEvent.click(screen.getByText('Register MCP Server'))

    await waitFor(() => {
      expect(putMock).toHaveBeenCalledWith(
        '/api/mcp-connectors/wger',
        expect.objectContaining({
          allow_tools: ['search_exercises', 'log_workout'],
          read_only_tools: ['search_exercises'],
        }),
      )
    })
  })

  it("opens a saved server's values on Edit and saves them all back with the change", async () => {
    getMock.mockResolvedValue({ servers: [savedServer({ agents: [] })] })
    putMock.mockResolvedValue({})

    drawWithQueries(<McpBlock />)
    expect(await screen.findByText(/no agents: no agent can use it/)).toBeTruthy()
    fireEvent.click(screen.getByLabelText('Edit MCP wgercatalogue'))

    const slug = screen.getByPlaceholderText('e.g. githubmcp') as HTMLInputElement
    expect(slug.value).toBe('wgercatalogue')
    expect(slug.readOnly).toBe(true)
    expect((screen.getByPlaceholderText('list_issues, get_pull_request') as HTMLInputElement).value).toBe(
      'search_ingredients, get_ingredient',
    )
    expect(screen.getByLabelText('search_ingredients: Only reads')).toBeChecked()
    expect(screen.getByLabelText('get_ingredient: Only reads')).toBeChecked()
    expect(screen.getByRole('alert').textContent).toMatch(/No agents listed/)

    fireEvent.change(screen.getByPlaceholderText(/Type agent IDs/), { target: { value: '700, 701' } })
    expect(screen.queryByRole('alert')).toBeNull()
    fireEvent.click(screen.getByText('Save changes'))

    await waitFor(() => {
      expect(putMock).toHaveBeenCalledWith('/api/mcp-connectors/wgercatalogue', {
        display_name: 'Fourteen catalogue',
        endpoint_url: 'https://catalogue.example.test/mcp',
        credential_id: 7,
        allow_tools: ['search_ingredients', 'get_ingredient'],
        max_tools: 30,
        trust_read_only_hints: false,
        read_only_tools: ['search_ingredients', 'get_ingredient'],
        agents: [700, 701],
      })
      expect(screen.getByText('Saved MCP server "wgercatalogue".')).toBeTruthy()
    })
  })

  it('does not add a server under a name that is taken, and keeps what was typed', async () => {
    getMock.mockResolvedValue({ servers: [savedServer({ agents: [700] })] })

    drawWithQueries(<McpBlock />)
    await screen.findByLabelText('Edit MCP wgercatalogue')
    fireEvent.click(screen.getByText(PAGE_ADD))
    fireEvent.change(screen.getByPlaceholderText('e.g. githubmcp'), { target: { value: 'WgerCatalogue' } })
    fireEvent.change(screen.getByPlaceholderText('https://mcp.internal.corp/mcp'), {
      target: { value: 'https://other.example.test/mcp' },
    })
    fireEvent.click(screen.getByText('Register MCP Server'))

    expect(await screen.findByText('An MCP server named "wgercatalogue" is already registered. Use Edit on it to change it.')).toBeTruthy()
    expect(putMock).not.toHaveBeenCalled()
    expect((screen.getByPlaceholderText('https://mcp.internal.corp/mcp') as HTMLInputElement).value).toBe('https://other.example.test/mcp')
  })

  it('opens Add empty after an Edit was closed', async () => {
    getMock.mockResolvedValue({ servers: [savedServer({ agents: [700] })] })

    drawWithQueries(<McpBlock />)
    expect(await screen.findByText(/1 agent\(s\)/)).toBeTruthy()
    fireEvent.click(screen.getByLabelText('Edit MCP wgercatalogue'))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    fireEvent.click(screen.getByText(PAGE_ADD))

    const slug = screen.getByPlaceholderText('e.g. githubmcp') as HTMLInputElement
    expect(slug.value).toBe('')
    expect(slug.readOnly).toBe(false)
    expect(screen.getByText('Register MCP Server')).toBeTruthy()
  })

  it('rejects non-numeric agent tokens with an inline alert and blocks PUT', async () => {
    getMock.mockResolvedValue({ servers: [savedServer({ agents: [700] })] })
    getAgentsMock.mockResolvedValue([
      { id: 700, name: 'Catalogue Runner' },
      { id: 701, name: 'Ops Triage' },
    ])

    drawWithQueries(<McpBlock />)
    fireEvent.click(await screen.findByLabelText('Edit MCP wgercatalogue'))

    const agentsInput = screen.getByPlaceholderText(/Type agent IDs/) as HTMLInputElement
    fireEvent.change(agentsInput, { target: { value: '700, planner' } })

    expect(agentsInput.getAttribute('aria-invalid')).toBe('true')
    const alert = screen.getByRole('alert')
    expect(alert.textContent).toMatch(/Invalid agent ID: planner/)

    const saveBtn = screen.getByText('Save changes') as HTMLButtonElement
    expect(saveBtn.disabled).toBe(true)
    fireEvent.click(saveBtn)
    expect(putMock).not.toHaveBeenCalled()
  })

  it('lets admins select workspace agents by name and sends the selected numeric IDs', async () => {
    getMock.mockResolvedValue({ servers: [savedServer({ agents: [700] })] })
    getAgentsMock.mockResolvedValue([
      { id: 700, name: 'Catalogue Runner' },
      { id: 701, name: 'Ops Triage' },
      { id: 702, name: 'Release Bot' },
    ])
    putMock.mockResolvedValue({})

    drawWithQueries(<McpBlock />)
    fireEvent.click(await screen.findByLabelText('Edit MCP wgercatalogue'))

    const runnerBox = (await screen.findByLabelText('Catalogue Runner (#700)')) as HTMLInputElement
    const triageBox = screen.getByLabelText('Ops Triage (#701)') as HTMLInputElement
    expect(runnerBox.checked).toBe(true)
    expect(triageBox.checked).toBe(false)

    fireEvent.click(triageBox)
    expect(triageBox.checked).toBe(true)
    expect((screen.getByPlaceholderText(/Type agent IDs/) as HTMLInputElement).value).toBe('700, 701')

    fireEvent.click(runnerBox)
    expect(runnerBox.checked).toBe(false)
    expect((screen.getByPlaceholderText(/Type agent IDs/) as HTMLInputElement).value).toBe('701')

    fireEvent.click(screen.getByText('Save changes'))
    await waitFor(() => {
      expect(putMock).toHaveBeenCalledWith(
        '/api/mcp-connectors/wgercatalogue',
        expect.objectContaining({ agents: [701] }),
      )
    })
  })

  it('falls back to validated numeric text input when getAgents fails', async () => {
    getMock.mockResolvedValue({ servers: [savedServer({ agents: [] })] })
    getAgentsMock.mockRejectedValue(new Error('agents unavailable'))
    putMock.mockResolvedValue({})

    drawWithQueries(<McpBlock />)
    fireEvent.click(await screen.findByLabelText('Edit MCP wgercatalogue'))

    const agentsInput = screen.getByPlaceholderText(/Type agent IDs/) as HTMLInputElement
    fireEvent.change(agentsInput, { target: { value: '0, -2, 700 701' } })
    expect(screen.getByRole('alert').textContent).toMatch(/0, -2, 700 701/)
    expect((screen.getByText('Save changes') as HTMLButtonElement).disabled).toBe(true)

    fireEvent.change(agentsInput, { target: { value: '700, 701' } })
    expect(screen.queryByRole('alert')).toBeNull()
    fireEvent.click(screen.getByText('Save changes'))

    await waitFor(() => {
      expect(putMock).toHaveBeenCalledWith(
        '/api/mcp-connectors/wgercatalogue',
        expect.objectContaining({ agents: [700, 701] }),
      )
    })
  })

  it('styles the slug read-only in edit mode and cancels via the inline Cancel button', async () => {
    getMock.mockResolvedValue({ servers: [savedServer({ agents: [700] })] })

    drawWithQueries(<McpBlock />)
    fireEvent.click(await screen.findByLabelText('Edit MCP wgercatalogue'))

    const slug = screen.getByPlaceholderText('e.g. githubmcp') as HTMLInputElement
    expect(slug.readOnly).toBe(true)
    expect(slug.getAttribute('aria-readonly')).toBe('true')
    expect(slug.className).toContain('bg-muted')
    expect(slug.className).toContain('cursor-not-allowed')
    expect(screen.getByText('Slug cannot be changed while editing')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByPlaceholderText('e.g. githubmcp')).toBeNull()
    expect(putMock).not.toHaveBeenCalled()

    // Opening Add afterward starts with an editable, empty slug.
    fireEvent.click(screen.getByText(PAGE_ADD))
    const freshSlug = screen.getByPlaceholderText('e.g. githubmcp') as HTMLInputElement
    expect(freshSlug.value).toBe('')
    expect(freshSlug.readOnly).toBe(false)
    expect(freshSlug.getAttribute('aria-readonly')).toBe('false')
  })
})

describe('Remove asks first (PRD-315 8.5)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    getAgentsMock.mockResolvedValue([])
    getMock.mockResolvedValue({ servers: [savedServer({ agents: [700] })] })
  })

  async function askToRemove(): Promise<HTMLElement> {
    drawWithQueries(<McpBlock />)
    fireEvent.click(await screen.findByRole('button', { name: 'Remove MCP wgercatalogue' }))
    return screen.findByRole('alertdialog', { name: 'Remove the MCP server Fourteen catalogue?' })
  }

  it('Cancel removes nothing', async () => {
    const question = await askToRemove()
    expect(question).toHaveTextContent('Every agent that uses it loses its tools.')
    fireEvent.click(within(question).getByRole('button', { name: 'Cancel' }))

    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(deleteMock).not.toHaveBeenCalled()
  })

  it('removes the server once confirmed, reads the list again and says so', async () => {
    deleteMock.mockResolvedValue({ removed: 'wgercatalogue' })
    const question = await askToRemove()
    getMock.mockResolvedValue({ servers: [] })
    fireEvent.click(within(question).getByRole('button', { name: 'Remove' }))

    await waitFor(() => expect(deleteMock).toHaveBeenCalledWith('/api/mcp-connectors/wgercatalogue'))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(screen.getByRole('status')).toHaveTextContent('Removed MCP server "wgercatalogue".')
    expect(screen.getByText(NO_SERVERS)).toBeTruthy()
  })

  it('stays open and says why when the server refuses', async () => {
    deleteMock.mockRejectedValue(new Error('That server is busy.'))
    const question = await askToRemove()
    fireEvent.click(within(question).getByRole('button', { name: 'Remove' }))

    await waitFor(() => expect(toastError).toHaveBeenCalledWith('That server is busy.'))
    await waitFor(() => expect(within(question).getByRole('button', { name: 'Remove' })).toBeEnabled())
    expect(screen.getByRole('alertdialog')).toBeTruthy()
  })
})

describe('parseAgentIdsInput', () => {
  it('separates unique positive integers from invalid tokens', () => {
    expect(parseAgentIdsInput('')).toEqual({ ids: [], invalidTokens: [] })
    expect(parseAgentIdsInput('700, 701, 700')).toEqual({ ids: [700, 701], invalidTokens: [] })
    expect(parseAgentIdsInput('700, planner, 0, -5, 1.5, 700 701, planner')).toEqual({
      ids: [700],
      invalidTokens: ['planner', '0', '-5', '1.5', '700 701'],
    })
  })
})

function savedServer(changes: Partial<McpServerView>): McpServerView {
  return {
    name: 'wgercatalogue',
    display_name: 'Fourteen catalogue',
    endpoint_url: 'https://catalogue.example.test/mcp',
    credential_id: 7,
    allow_tools: ['search_ingredients', 'get_ingredient'],
    max_tools: 30,
    trust_read_only_hints: false,
    read_only_tools: ['search_ingredients', 'get_ingredient'],
    agents: [],
    discovered_tool_count: 28,
    effective_tool_count: 2,
    tools: [],
    ...changes,
  }
}
