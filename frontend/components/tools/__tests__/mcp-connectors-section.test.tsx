import { describe, expect, it, vi, beforeEach } from 'vitest'
import { render, screen, waitFor, fireEvent } from '@testing-library/react'

import { McpConnectorsSection, type McpServerView } from '../mcp-connectors-section'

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

describe('McpConnectorsSection (PRD-295 S2.2)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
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

    render(<McpConnectorsSection />)

    await waitFor(() => {
      expect(screen.getByText('Remote & In-VPC MCP Servers')).toBeTruthy()
    })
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

    render(<McpConnectorsSection />)
    fireEvent.click(await screen.findByText('Add MCP Server'))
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

    render(<McpConnectorsSection />)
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

  it('opens Add empty after an Edit was closed', async () => {
    getMock.mockResolvedValue({ servers: [savedServer({ agents: [700] })] })

    render(<McpConnectorsSection />)
    expect(await screen.findByText(/1 agent\(s\)/)).toBeTruthy()
    fireEvent.click(screen.getByLabelText('Edit MCP wgercatalogue'))
    fireEvent.click(screen.getByText('Close'))
    fireEvent.click(screen.getByText('Add MCP Server'))

    const slug = screen.getByPlaceholderText('e.g. githubmcp') as HTMLInputElement
    expect(slug.value).toBe('')
    expect(slug.readOnly).toBe(false)
    expect(screen.getByText('Register MCP Server')).toBeTruthy()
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
