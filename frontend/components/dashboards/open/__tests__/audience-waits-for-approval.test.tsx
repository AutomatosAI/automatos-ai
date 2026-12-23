/**
 * PRD-300 §5.4 (23 Dec 2026) — showing a dashboard to everyone, where changes need approval. The server keeps the
 * dashboard with its managers and answers the version that waits; "Who can see it" then says it waits for another
 * owner or admin, never that only managers can see it by choice. Where it takes effect at once, and when narrowing
 * it, the outcome is said as before. `apiClient`, the workspace and the toast are mocked.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'

const api = vi.hoisted(() => ({ changeDashboard: vi.fn() }))
const workspaceState = vi.hoisted(() => ({ workspace: { id: 'ws-1', name: 'Acme', role: 'owner', dashboards: true } }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
vi.mock('sonner', () => ({ toast }))

import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { DASHBOARD_ID, RECORD } from '@/lib/dashboards/__tests__/fixtures'
import {
  SAVED_MANAGERS_ONLY,
  SAVE_WHO_CAN_SEE,
  WHO_CAN_SEE,
  everyoneIn,
  everyoneOnceApproved,
  savedEveryone,
} from '@/lib/dashboards/labels'
import type { Audience } from '@/lib/dashboards/types'

import { AudienceDialog } from '../audience-dialog'
import { changeOf } from './open-fixtures'

const WAITING = { version: 'v-2', by_you: true, created_at: '2026-12-23T09:00:00Z', note: null, saved_by_name: 'Ana' }

function saveAs(from: Audience, to: RegExp) {
  renderWithQuery(<AudienceDialog open onOpenChange={() => undefined} dashboard={{ ...RECORD, audience: from }} workspace="Acme" />)
  const dialog = screen.getByRole('dialog', { name: WHO_CAN_SEE })
  fireEvent.click(within(dialog).getByRole('radio', { name: to }))
  fireEvent.click(within(dialog).getByRole('button', { name: SAVE_WHO_CAN_SEE }))
}

describe('Who can see it, where showing it to everyone waits', () => {
  afterEach(() => {
    cleanup()
    vi.clearAllMocks()
  })

  it('says showing it to everyone waits for another owner or admin when the answer keeps it with managers', async () => {
    api.changeDashboard.mockResolvedValue({ ...changeOf({ audience: 'managers' }), waiting: WAITING })
    saveAs('managers', new RegExp(`^${everyoneIn('Acme')}`))

    await waitFor(() => expect(toast.success).toHaveBeenCalledWith(everyoneOnceApproved('Acme')))
    expect(api.changeDashboard).toHaveBeenCalledWith(DASHBOARD_ID, { audience: 'workspace' })
  })

  it('says everyone can see it when it takes effect at once', async () => {
    api.changeDashboard.mockResolvedValue(changeOf({ audience: 'workspace' }))
    saveAs('managers', new RegExp(`^${everyoneIn('Acme')}`))

    await waitFor(() => expect(toast.success).toHaveBeenCalledWith(savedEveryone('Acme')))
  })

  it('says only managers can see it when it is narrowed, whatever waits', async () => {
    api.changeDashboard.mockResolvedValue({ ...changeOf({ audience: 'managers' }), waiting: WAITING })
    saveAs('workspace', /^Managers only/)

    await waitFor(() => expect(toast.success).toHaveBeenCalledWith(SAVED_MANAGERS_ONLY))
  })
})
