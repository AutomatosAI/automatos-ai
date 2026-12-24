/**
 * PRD-297 Wave 3 (US-301, §5.6, D2/D4) — ModuleRoomCrews and RoomKindCrewDialog tests.
 *
 * Verifies:
 * - Listing a module's room kinds with their current crews and purposes.
 * - Showing the suggestion_changed banner and triggering "Use updated suggestion" (DELETE .../crew).
 * - Opening the Edit crew dialog, showing the D4 add notice, unchecking a granted agent to reveal the
 *   "still works with module" revocation checkbox, and saving with `revoke_module_agent_ids` (PUT .../crew).
 */
import React from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const roomApi = vi.hoisted(() => ({
  listRoomKinds: vi.fn(),
  getRoomKindCrew: vi.fn(),
  updateRoomKindCrew: vi.fn(),
  resetRoomKindCrew: vi.fn(),
}))
const apiClientMock = vi.hoisted(() => ({
  getAgents: vi.fn(),
}))
const toastMock = vi.hoisted(() => ({
  success: vi.fn(),
  error: vi.fn(),
}))

vi.mock('@/lib/rooms/api', () => roomApi)
vi.mock('@/lib/api-client', () => ({ apiClient: apiClientMock }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: 'owner' } }),
}))
vi.mock('sonner', () => ({ toast: toastMock }))

import { moduleRow } from '@/lib/modules/__tests__/module-row-fixture'
import { ModuleRoomCrews } from '../module-room-crews'

function renderWithQuery(node: React.ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}>{node}</QueryClientProvider>)
}

const ON_MODULE_WITH_ROOMS = moduleRow({
  id: 'acme.ops',
  name: 'Operations',
  state: 'on',
  on: { value: true, reason: null },
  parts: [{ socket: 'rooms', form: 'data', files: ['parts/rooms/kinds.json'], left_out_for: null }],
})

const REVIEW_KIND = {
  name: 'acme.ops/review',
  label: 'Review',
  module: 'acme.ops',
  auto: true,
  agents: 2,
  crew: [
    { id: 10, name: 'Watchkeeper', purpose: 'Watches alerts', is_auto: false },
    { id: 20, name: 'Specialist', purpose: 'Handles escalations', is_auto: false },
    { id: 1, name: 'Auto', purpose: null, is_auto: true },
  ],
  is_custom_crew: true,
  suggestion_changed: true,
}

const CREW_DETAIL = {
  room_kind: 'acme.ops/review',
  module_id: 'acme.ops',
  kind_name: 'review',
  label: 'Review',
  is_custom_crew: true,
  include_auto: true,
  agent_ids: [10, 20],
  crew: [
    { id: 10, name: 'Watchkeeper', purpose: 'Watches alerts', is_auto: false, is_module_agent: true, has_explicit_grant: false },
    { id: 20, name: 'Specialist', purpose: 'Handles escalations', is_auto: false, is_module_agent: false, has_explicit_grant: true },
    { id: 1, name: 'Auto', purpose: null, is_auto: true, is_module_agent: false, has_explicit_grant: false },
  ],
  left_out: [],
  suggested: {
    agents: [{ id: 10, external_id: 'ext-watch', name: 'Watchkeeper', purpose: 'Watches alerts' }],
    auto: false,
  },
  suggestion_changed: true,
  max_agents: 10,
}

beforeEach(() => {
  vi.clearAllMocks()
  roomApi.listRoomKinds.mockResolvedValue([
    { name: 'channel', label: 'Channel', module: null, auto: false, agents: 0 },
    REVIEW_KIND,
  ])
  roomApi.getRoomKindCrew.mockResolvedValue(CREW_DETAIL)
  apiClientMock.getAgents.mockResolvedValue([
    { id: 10, name: 'Watchkeeper', job_title: 'Watches alerts', status: 'active', configuration: {} },
    { id: 20, name: 'Specialist', job_title: 'Handles escalations', status: 'active', configuration: { modules: ['acme.ops'] } },
    { id: 30, name: 'New Helper', job_title: 'Drafts updates', status: 'active', configuration: {} },
  ])
})

afterEach(() => {
  cleanup()
})

describe('ModuleRoomCrews & RoomKindCrewDialog (PRD-297 US-301)', () => {
  it('renders room kinds with their current crew and resets when clicking Use updated suggestion', async () => {
    roomApi.resetRoomKindCrew.mockResolvedValue({
      ...CREW_DETAIL,
      is_custom_crew: false,
      suggestion_changed: false,
      include_auto: false,
      agent_ids: [10],
    })

    renderWithQuery(<ModuleRoomCrews row={ON_MODULE_WITH_ROOMS} />)

    const kindRow = await screen.findByTestId('module-room-kind-review')
    expect(within(kindRow).getByText('Review')).toBeTruthy()
    expect(within(kindRow).getByText('Custom crew')).toBeTruthy()
    expect(within(kindRow).getByText('Watchkeeper')).toBeTruthy()
    expect(within(kindRow).getByText('Specialist')).toBeTruthy()

    const banner = within(kindRow).getByTestId('module-room-kind-changed-review')
    fireEvent.click(within(banner).getByRole('button', { name: 'Use updated suggestion' }))

    await waitFor(() => expect(roomApi.resetRoomKindCrew).toHaveBeenCalledWith('acme.ops', 'review'))
  })

  it('shows the D4 notice, lets a manager add an agent and optionally revoke a removed agent grant', async () => {
    roomApi.updateRoomKindCrew.mockResolvedValue({
      ...CREW_DETAIL,
      agent_ids: [10, 30],
      include_auto: false,
      suggestion_changed: false,
      granted_agent_ids: [30],
      revoked_agent_ids: [20],
      still_working_with: [],
    })

    renderWithQuery(<ModuleRoomCrews row={ON_MODULE_WITH_ROOMS} />)
    await screen.findByTestId('module-room-kind-review')

    fireEvent.click(screen.getByRole('button', { name: 'Edit crew' }))
    const dialog = await screen.findByTestId('room-kind-crew-dialog')
    expect(within(dialog).getByTestId('crew-d4-notice').textContent).toContain('grants it access to work with Operations')

    // Wait for workspace agents to render
    await within(dialog).findByText('New Helper')

    // Uncheck Auto, uncheck Specialist (which has an explicit grant), and check New Helper
    fireEvent.click(within(dialog).getByLabelText('Include Auto'))
    fireEvent.click(within(dialog).getByLabelText(/Specialist/))
    fireEvent.click(within(dialog).getByLabelText(/New Helper/))

    // D4 removal callout appears offering to revoke Specialist's module grant in the same step
    const removalBox = within(dialog).getByTestId('crew-removed-still-working-with')
    fireEvent.click(within(removalBox).getByLabelText('Also stop Specialist from working with Operations'))

    fireEvent.click(within(dialog).getByRole('button', { name: 'Save crew' }))

    await waitFor(() =>
      expect(roomApi.updateRoomKindCrew).toHaveBeenCalledWith('acme.ops', 'review', {
        agent_ids: [10, 30],
        include_auto: false,
        revoke_module_agent_ids: [20],
      }),
    )
  })

  it('offers every agent of a workspace with more than 100', async () => {
    const roster = Array.from({ length: 101 }, (_, i) => ({ id: 100 + i, name: `Helper ${i + 1}`, status: 'active', configuration: {} }))
    apiClientMock.getAgents.mockImplementation(async (skip: number, limit: number) => roster.slice(skip, skip + limit))
    renderWithQuery(<ModuleRoomCrews row={ON_MODULE_WITH_ROOMS} />)
    await screen.findByTestId('module-room-kind-review')
    fireEvent.click(screen.getByRole('button', { name: 'Edit crew' }))

    expect(await within(await screen.findByTestId('room-kind-crew-dialog')).findByText('Helper 101')).toBeTruthy()
  })
})
