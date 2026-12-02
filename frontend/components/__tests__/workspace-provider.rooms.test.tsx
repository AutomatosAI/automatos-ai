/**
 * PRD-289 Wave 1 (US-108) — whether rooms are on reaches the WorkspaceProvider. GET /api/workspaces/current answers
 * `rooms: bool(ROOMS_ENABLED)`; the provider maps it onto `workspace.rooms`, and anything but `true` (off, or a server
 * that does not send it yet) is false, so the Rooms menu item and page stay hidden.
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
  usePathname: () => '/rooms',
}))

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { WorkspaceProvider, useWorkspace } from '../workspace-provider'

function Probe() {
  const { workspace, isLoading } = useWorkspace()
  if (isLoading) return <div>loading</div>
  return <span data-testid="rooms">{String(workspace?.rooms)}</span>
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

describe('WorkspaceProvider — the rooms switch (PRD-289)', () => {
  beforeEach(() => {
    getTokenMock.mockClear()
    process.env.NEXT_PUBLIC_API_URL = 'http://api.test'
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('is true when the server says rooms are on', async () => {
    renderWith({ ...BASE_RESPONSE, rooms: true })
    await waitFor(() => expect(screen.getByTestId('rooms')).toHaveTextContent('true'))
  })

  it('is false when the server says they are off, or says nothing', async () => {
    renderWith({ ...BASE_RESPONSE, rooms: false })
    await waitFor(() => expect(screen.getByTestId('rooms')).toHaveTextContent('false'))
  })

  it('is false when the field is missing', async () => {
    renderWith({ ...BASE_RESPONSE })
    await waitFor(() => expect(screen.getByTestId('rooms')).toHaveTextContent('false'))
  })
})
