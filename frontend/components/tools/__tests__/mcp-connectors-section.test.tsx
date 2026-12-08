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
            },
            {
              name: 'merge_pull_request',
              full_name: 'mcp_githubmcp_merge_pull_request',
              description: 'Merge PR',
              permission_level: 'external_write',
              requires_confirmation: true,
              allowed: false,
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
    expect(screen.getByText('merge_pull_request (external_write)')).toBeTruthy()

    fireEvent.click(screen.getByText('Refresh Schemas'))
    await waitFor(() => {
      expect(postMock).toHaveBeenCalledWith('/api/mcp-connectors/githubmcp/refresh', {})
      expect(screen.getByText(/icons stripped/)).toBeTruthy()
    })
  })
})
