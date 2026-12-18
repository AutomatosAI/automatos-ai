import { describe, expect, it, vi, beforeEach } from 'vitest'
import { render, screen, waitFor, fireEvent } from '@testing-library/react'

import { McpConnectorsSection } from '../mcp-connectors-section'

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
})
