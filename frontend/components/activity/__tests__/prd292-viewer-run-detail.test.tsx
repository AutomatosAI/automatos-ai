/**
 * PRD-292 §4.10 (US-208, D11) — a run's detail on Classic's Activity: a viewer reads it, and Re-run and Edit are not
 * drawn; anyone who can act keeps both.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import type { ActivityFeedItem } from '@/hooks/use-activity-api'

const workspace = vi.hoisted(() => ({ canEdit: true }))

vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock('@/hooks/use-playbook-api', () => ({ useExecutePlaybook: () => ({ mutate: vi.fn(), isLoading: false }) }))
vi.mock('@/components/workspace-provider', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/components/workspace-provider')>()),
  useWorkspaceOptional: () => ({ isLoading: false, canEdit: workspace.canEdit }),
}))

import { ExecutionDetail } from '../execution-detail'

const RUN: ActivityFeedItem = {
  id: 'recipe-55',
  type: 'recipe',
  name: 'Weekly digest',
  status: 'completed',
  started_at: null,
  completed_at: null,
  duration_seconds: null,
  agent: null,
  agents: [],
  summary: '',
  source_id: '9',
  source_url: null,
  trigger: 'manual',
  error_message: null,
}

afterEach(() => {
  cleanup()
  workspace.canEdit = true
})

describe("a run's detail and a viewer", () => {
  it('draws Re-run and Edit Playbook for someone who can act', () => {
    render(<ExecutionDetail item={RUN} />)
    expect(screen.getByRole('button', { name: /Re-run/ })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Edit Playbook/ })).toBeInTheDocument()
  })

  it('draws neither for a viewer', () => {
    workspace.canEdit = false
    render(<ExecutionDetail item={RUN} />)
    expect(screen.queryByRole('button', { name: /Re-run/ })).toBeNull()
    expect(screen.queryByRole('button', { name: /Edit Playbook/ })).toBeNull()
  })
})
