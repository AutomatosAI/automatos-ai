/**
 * PRD-286 Wave 5 (US-504) — the agent Tools tab, for an app of this agent's whose sign-in expired.
 *
 * The picker reads `GET /api/tools/connected` through useWorkspaceApps, as it already does: an entry under
 * `needs_connecting` with `reason: "expired"` marks the agent's own row "Sign-in expired", and its Connect reads
 * Reconnect (the same connect route). No other request is made. An entry with no reason, or `"agents"`, keeps
 * the row "Not connected" with Connect. Rendered for real over an apiClient double, as agent-tools-picker.test.tsx.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))
const ws = vi.hoisted(() => ({ role: 'owner', loading: false }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/auth-hooks', () => ({ useAuth: () => ({ isLoaded: true, isSignedIn: true }) }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: ws.loading ? null : { role: ws.role }, isLoading: ws.loading }),
}))

import { ASK_TO_CONNECT, SIGN_IN_EXPIRED } from '@/components/tools/copy'
import { AgentToolsPicker } from '../agent-tools-picker'
import type { AgentAssignedTool } from '../agent-tool'
import { NOT_CONNECTED } from '../picker-copy'

const GMAIL = {
  id: 3, app_name: 'GMAIL', status: 'active', display_name: 'Gmail', description: 'Email by Google.',
  logo_url: null, categories: ['Communication'], action_count: 12, trigger_count: 2, agents: [],
}
const SLACK_ASSIGNED: AgentAssignedTool = { id: 9, name: 'SLACK', description: 'Team chat.', provider: 'Composio', connected: false }
const SLACK_EXPIRED = { app_name: 'SLACK', reason: 'expired', agents: [] }

const FOLD = { savedIds: [9], opening: { open: false, onOpenChange: () => undefined } }

let workspaceApps: { apps: unknown[]; total: number; needs_connecting: unknown[] }

function answer(path: string): unknown {
  const url = new URL(path, 'http://core.test')
  if (url.pathname === '/api/tools/connected') return workspaceApps
  if (url.pathname === '/api/tools/marketplace') return { apps: [], total_apps: 0 }
  return null
}

function renderPicker() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return render(<AgentToolsPicker selectedIds={[9]} onChange={() => undefined} fold={FOLD} agentTools={[SLACK_ASSIGNED]} />, { wrapper })
}

/** Waits for the SLACK row once the workspace's apps are read: GMAIL's row shows they are. */
async function slackRow(): Promise<HTMLElement> {
  return waitFor(() => {
    const rows = screen.queryAllByTestId('picker-app')
    const slack = rows.find((element) => element.getAttribute('data-app') === 'SLACK')
    if (!slack || !rows.some((element) => element.getAttribute('data-app') === 'GMAIL')) throw new Error('rows not drawn')
    return slack
  })
}

function getCalls(): string[] {
  return api.get.mock.calls.map(([path]) => String(path))
}

beforeEach(() => {
  ws.role = 'owner'
  ws.loading = false
  workspaceApps = { apps: [GMAIL], total: 1, needs_connecting: [SLACK_EXPIRED] }
  api.get.mockImplementation(async (path: string) => answer(path))
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  api.get.mockReset()
  api.post.mockReset()
})

describe('this agent’s app whose sign-in expired', () => {
  it('is marked "Sign-in expired", with Reconnect, from the workspace apps already read', async () => {
    renderPicker()

    const slack = await slackRow()
    await waitFor(() => expect(slack).toHaveAttribute('data-expired', 'true'))
    expect(slack).toHaveAttribute('data-connected', 'false')
    expect(slack).toHaveTextContent(SIGN_IN_EXPIRED)
    expect(slack).not.toHaveTextContent(NOT_CONNECTED)
    expect(within(slack).getByRole('button', { name: 'Reconnect SLACK' })).toHaveTextContent('Reconnect')
    expect(getCalls().every((path) => path.startsWith('/api/tools/connected'))).toBe(true)
  })

  it('Reconnect starts the same connect route', async () => {
    const popup = { closed: false, close: vi.fn(), location: { href: 'about:blank' } }
    vi.spyOn(window, 'open').mockImplementation(() => popup as unknown as Window)
    api.post.mockResolvedValue({ redirect_url: 'https://auth.example/slack' })
    renderPicker()

    const slack = await slackRow()
    fireEvent.click(await within(slack).findByRole('button', { name: 'Reconnect SLACK' }))

    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/composio/connect/SLACK', expect.objectContaining({
      callback_url: expect.stringContaining('/tools/callback?connected=SLACK'),
    })))
  })

  it('an editor reads who can connect, with no Reconnect', async () => {
    ws.role = 'editor'
    renderPicker()

    const slack = await slackRow()
    await waitFor(() => expect(slack).toHaveTextContent(SIGN_IN_EXPIRED))
    expect(within(slack).queryByRole('button', { name: /Reconnect/ })).not.toBeInTheDocument()
    expect(within(slack).getByTestId('ask-to-connect')).toHaveTextContent(ASK_TO_CONNECT)
  })
})

describe('this agent’s app that agents need, or with no reason', () => {
  it.each([
    ['agents', { ...SLACK_EXPIRED, reason: 'agents' }],
    ['no reason', { app_name: 'SLACK', agents: [] }],
  ])('%s: stays "Not connected" with Connect', async (_label, entry) => {
    workspaceApps = { ...workspaceApps, needs_connecting: [entry] }
    renderPicker()

    const slack = await slackRow()
    expect(slack).not.toHaveAttribute('data-expired')
    expect(slack).toHaveTextContent(NOT_CONNECTED)
    expect(within(slack).getByRole('button', { name: 'Connect SLACK' })).toBeInTheDocument()
  })
})
