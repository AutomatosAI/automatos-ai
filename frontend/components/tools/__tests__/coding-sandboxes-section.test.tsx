import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import React from 'react'

import { CodingSandboxesSection } from '../coding-sandboxes-section'
import type { SandboxStatusView } from '../sandbox-types'
import { useCodingSandboxes } from '../use-coding-sandboxes'
import { OPEN } from './open-block'

const mockGet = vi.fn()
const mockDelete = vi.fn()

vi.mock('@/lib/api-client', () => ({
  apiClient: {
    get: (...args: unknown[]) => mockGet(...args),
    delete: (...args: unknown[]) => mockDelete(...args),
  },
}))

vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-1', loading: false, error: null }) }))

const toastError = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: toastError }) }))

afterEach(() => {
  cleanup()
  toastError.mockReset()
  mockGet.mockReset()
  mockDelete.mockReset()
})

/** The block, open, with its state from the hook the page uses. */
function SandboxesBlock() {
  return <CodingSandboxesSection state={useCodingSandboxes()} opening={OPEN} />
}

/** The question TASK-101's Destroy asks. */
async function askToDestroy(): Promise<HTMLElement> {
  fireEvent.click(await screen.findByRole('button', { name: 'Destroy sandbox TASK-101' }))
  return screen.findByRole('alertdialog', { name: 'Destroy the sandbox TASK-101?' })
}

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
    {
      id: 8,
      action: 'git_proxy_push',
      success: true,
      error_message: null,
      metadata: { repo: 'acme/demo-webapp', status: 200, refs: ['refs/heads/automatos/task-TASK-101-fix'] },
      created_at: '2026-12-07T23:06:00Z',
    },
  ],
}

describe('CodingSandboxesSection', () => {
  it('hides quietly when the endpoint returns an unexpected shape (e.g. array mock)', async () => {
    mockGet.mockResolvedValueOnce([])
    const { container } = render(<SandboxesBlock />)
    await waitFor(() => expect(mockGet).toHaveBeenCalled())
    expect(container).toBeEmptyDOMElement()
  })

  it('renders runtime health, active sessions, audit refs/status, and asks before Destroy', async () => {
    mockGet.mockResolvedValueOnce(sampleStatus).mockResolvedValueOnce({ ...sampleStatus, sessions: [] })
    mockDelete.mockResolvedValueOnce({ destroyed: true })

    render(<SandboxesBlock />)

    expect(await screen.findByRole('button', { name: 'Coding sandboxes' })).toBeInTheDocument()
    expect(screen.getByText('docker_local')).toBeInTheDocument()
    expect(screen.getByText('TASK-101')).toBeInTheDocument()
    expect(screen.getByText(/Recent Sandbox & Branch-Guard Audit \(2\)/)).toBeInTheDocument()
    expect(screen.getByText('HTTP 200')).toBeInTheDocument()
    expect(screen.getByText('(refs/heads/automatos/task-TASK-101-fix)')).toBeInTheDocument()

    // Destroy asks, by the sandbox's name, before anything is sent
    const question = await askToDestroy()
    expect(question).toHaveTextContent('Work in it that was not pushed is lost.')
    expect(mockDelete).not.toHaveBeenCalled()

    fireEvent.click(within(question).getByRole('button', { name: 'Destroy' }))

    await waitFor(() =>
      expect(mockDelete).toHaveBeenCalledWith('/api/sandboxes/11111111-1111-4111-8111-111111111111'),
    )
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(screen.getByRole('status')).toHaveTextContent(/Destroyed sandbox session 11111111/)
  })

  it('Cancel destroys nothing', async () => {
    mockGet.mockResolvedValue(sampleStatus)
    render(<SandboxesBlock />)
    fireEvent.click(within(await askToDestroy()).getByRole('button', { name: 'Cancel' }))

    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(mockDelete).not.toHaveBeenCalled()
  })

  it('keeps the question open and says why when the server refuses, and reads the sessions again', async () => {
    mockGet.mockResolvedValue(sampleStatus)
    mockDelete.mockRejectedValue(new Error('Destroy failed; teardown will be retried.'))
    render(<SandboxesBlock />)
    const question = await askToDestroy()
    fireEvent.click(within(question).getByRole('button', { name: 'Destroy' }))

    await waitFor(() => expect(toastError).toHaveBeenCalledWith('Destroy failed; teardown will be retried.'))
    await waitFor(() => expect(within(question).getByRole('button', { name: 'Destroy' })).toBeEnabled())
    expect(screen.getByRole('alertdialog')).toBeInTheDocument()
    expect(mockGet).toHaveBeenCalledTimes(2)
  })

  it('shows accurate copy when policy plane is off and allowed_images is enforced by the runner', async () => {
    mockGet.mockResolvedValueOnce({
      ...sampleStatus,
      policy_plane_mode: 'off',
      allowed_images: [],
      sessions: [],
      recent_audits: [],
    })
    render(<SandboxesBlock />)
    expect(await screen.findByText('Sandbox tools always ask for approval')).toBeInTheDocument()
    expect(screen.getByText('Enforced by the runner')).toBeInTheDocument()
  })
})
