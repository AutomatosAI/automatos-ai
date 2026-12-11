/**
 * PRD-300 Wave 2 (US-209) — whether dashboards are on reaches the WorkspaceProvider. GET /api/workspaces/current
 * answers `dashboards: bool(DASHBOARDS_ENABLED)`; the provider maps it onto `workspace.dashboards`, and anything but
 * `true` (off, or a server that does not send it) is false, so the Dashboards page stays hidden.
 * Pure/mocked: Clerk auth, navigation and fetch are stubbed; no server.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'

const { getTokenMock } = vi.hoisted(() => ({
  getTokenMock: vi.fn(async () => 'test-token'),
}))

vi.mock('@clerk/nextjs', () => ({
  useAuth: () => ({ isSignedIn: true, getToken: getTokenMock }),
  useOrganization: () => ({ organization: null }),
  useUser: () => ({ isLoaded: true, isSignedIn: true, user: null }),
  useSession: () => ({ isLoaded: true, isSignedIn: true, session: null }),
  useClerk: () => ({ signOut: async () => {} }),
}))

vi.mock('next/navigation', () => ({
  usePathname: () => '/dashboards',
}))

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { WorkspaceProvider, useWorkspace } from '../workspace-provider'

function Probe() {
  const { workspace, isLoading } = useWorkspace()
  if (isLoading) return <div>loading</div>
  return <span data-testid="dashboards">{String(workspace?.dashboards)}</span>
}

const BASE_RESPONSE = {
  id: 'ws-1',
  name: 'Acme',
  slug: 'acme',
  plan: 'basic',
  role: 'owner',
  plan_limits: {},
  webhook_url: null,
  webhook_key: null,
  settings: {},
}

function renderWith(body: unknown) {
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, status: 200, json: async () => body })))
  render(
    <QueryClientProvider client={new QueryClient()}>
      <WorkspaceProvider>
        <Probe />
      </WorkspaceProvider>
    </QueryClientProvider>,
  )
}

describe('WorkspaceProvider — the dashboards switch (PRD-300)', () => {
  beforeEach(() => {
    getTokenMock.mockClear()
    process.env.NEXT_PUBLIC_API_URL = 'http://api.test'
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('is true when the server says dashboards are on', async () => {
    renderWith({ ...BASE_RESPONSE, dashboards: true })
    await waitFor(() => expect(screen.getByTestId('dashboards')).toHaveTextContent('true'))
  })

  it('is false when the server says they are off', async () => {
    renderWith({ ...BASE_RESPONSE, dashboards: false })
    await waitFor(() => expect(screen.getByTestId('dashboards')).toHaveTextContent('false'))
  })

  it('is false when the field is missing', async () => {
    renderWith({ ...BASE_RESPONSE })
    await waitFor(() => expect(screen.getByTestId('dashboards')).toHaveTextContent('false'))
  })
})
