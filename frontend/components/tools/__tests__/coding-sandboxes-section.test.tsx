import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import React from 'react'

import { CodingSandboxesSection, type SandboxStatusView } from '../coding-sandboxes-section'

const mockGet = vi.fn()
const mockDelete = vi.fn()

vi.mock('@/lib/api-client', () => ({
  apiClient: {
    get: (...args: unknown[]) => mockGet(...args),
    delete: (...args: unknown[]) => mockDelete(...args),
  },
}))

afterEach(() => {
  cleanup()
  mockGet.mockReset()
  mockDelete.mockReset()
})

const sampleStatus: SandboxStatusView = {
  allows_coding_sandboxes: true,
  edition: 'local',
  allowed_drivers: ['docker_local'],
  registered_drivers: ['docker_local'],
  default_driver: 'docker_local',
  allowed_images: ['automatos-demo-sandbox:local'],
  max_ttl_seconds: 3600,
  max_concurrent_per_workspace: 3,
  policy_plane_mode: 'on',
  git_proxy_configured: true,
  runner_configured: true,
  sessions: [
    {
      session_id: '11111111-1111-4111-8111-111111111111',
      task_id: 'TASK-101',
      agent_id: 31,
      driver: 'docker_local',
      status: 'active',
      repo: 'acme/demo-webapp',
      branch_prefix: 'automatos/task-TASK-101',
      image_ref: 'automatos-demo-sandbox:local',
      egress_mode: 'git_proxy_only',
      allow_write: true,
      created_at: '2026-12-07T23:00:00Z',
      expires_at: '2026-12-08T00:00:00Z',
      destroyed_at: null,
    },
  ],
  recent_audits: [
    {
      id: 7,
      action: 'git_proxy_push_denied',
      success: false,
      error_message: 'ref refs/heads/main is outside prefix',
      metadata: { repo: 'acme/demo-webapp', ref: 'refs/heads/main' },
      created_at: '2026-12-07T23:05:00Z',
    },
  ],
}

describe('CodingSandboxesSection', () => {
  it('hides quietly when the endpoint returns an unexpected shape (e.g. array mock)', async () => {
    mockGet.mockResolvedValueOnce([])
    const { container } = render(<CodingSandboxesSection />)
    await waitFor(() => expect(mockGet).toHaveBeenCalled())
    expect(container).toBeEmptyDOMElement()
  })

  it('renders runtime health, active sessions, audit trail, and supports Destroy', async () => {
    mockGet.mockResolvedValueOnce(sampleStatus).mockResolvedValueOnce({ ...sampleStatus, sessions: [] })
    mockDelete.mockResolvedValueOnce({ destroyed: true })

    render(<CodingSandboxesSection />)

    expect(await screen.findByText('Coding Sandboxes & Git Branch-Guard Proxy')).toBeInTheDocument()
    expect(screen.getByText('docker_local')).toBeInTheDocument()
    expect(screen.getByText('TASK-101')).toBeInTheDocument()
    expect(screen.getByText(/Recent Sandbox & Branch-Guard Audit \(1\)/)).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /Destroy/i }))

    await waitFor(() =>
      expect(mockDelete).toHaveBeenCalledWith('/api/sandboxes/11111111-1111-4111-8111-111111111111'),
    )
    expect(await screen.findByRole('status')).toHaveTextContent(/Destroyed sandbox session 11111111/)
  })
})
