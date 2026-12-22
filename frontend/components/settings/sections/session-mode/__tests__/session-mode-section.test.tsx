/**
 * PRD-234 S4, PRD-293 US-411 — Settings → Session mode on the section frame. Off, it says so with how to turn it
 * on and asks for nothing more; on, it draws the paired computers, the two choices and the folders from the
 * reads. A computers list that did not load is the failed card with Retry, never "No computer paired yet", and
 * Retry reads again. Read-only draws each choice in words with no radio and no pairing button. Each choice
 * applies at once with only its own field (no Save bar), says "Saved", and a refused one goes back and says why.
 * A pairing code is shown once as the command to run. Every card but the first opens and closes (PRD-315 1.15).
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn(), post: vi.fn(), getBaseUrl: () => 'http://localhost:8000' }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/session-mode',
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/hooks/use-studio-theme', () => ({ useThemeLayout: () => 'fallback', useActiveTheme: () => null }))

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { SessionModeSection } from '../session-mode-section'

const SETTINGS = {
  default_folder: 'sessions',
  default_folder_explicit: false,
  local_projects_dir: '/Users/me/Development',
  projects_mount: 'rw',
  workspace_dir: '/Users/me/Development/deliverables',
  host_allowed_roots: ['/Users/me/Development'],
  permission_mode: 'edits',
}
const HOSTS = [{ id: 'abcdef1234567890', name: 'laptop', status: 'paired', online: false }]

interface Answers {
  enabled?: boolean
  hosts?: () => Promise<unknown>
  put?: () => Promise<unknown>
}

function answer({ enabled = true, hosts = async () => ({ hosts: HOSTS }), put = async () => ({}) }: Answers = {}) {
  api.request.mockImplementation((endpoint: string, init?: { method?: string }) => {
    if (endpoint === '/health') return Promise.resolve({ status: 'healthy', edition: 'local', cli_runtime_enabled: enabled })
    if (endpoint === '/api/v1/cli-hosts') return hosts()
    if (endpoint === '/api/v1/cli-hosts/settings') return init?.method === 'PUT' ? put() : Promise.resolve(SETTINGS)
    return Promise.reject(new Error(`unexpected call to ${endpoint}`))
  })
}

function renderSection(readOnly = false) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <SessionModeSection isOperator readOnly={readOnly} />
    </QueryClientProvider>,
  )
}

const radio = (testId: string) => screen.getByTestId(testId).querySelector('input') as HTMLInputElement
const puts = () => api.request.mock.calls.filter(([, init]) => init?.method === 'PUT')

/** The section once it has read, with its cards opened. */
async function renderOpen(readOnly = false) {
  const view = renderSection(readOnly)
  fireEvent.click(await screen.findByRole('button', { name: 'Open all' }))
  return view
}

beforeEach(() => {
  window.localStorage.clear()
  api.request.mockReset()
  api.post.mockReset()
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Session mode, read', () => {
  it('says session mode is off and how to turn it on, and reads nothing more', async () => {
    answer({ enabled: false })
    renderSection()
    expect(await screen.findByText('Session mode is off on this install.')).toBeInTheDocument()
    expect(screen.getByTestId('session-mode-on')).toHaveTextContent('Off')
    expect(screen.queryByTestId('session-hosts')).toBeNull()
    expect(api.request.mock.calls.map(([endpoint]) => endpoint)).toEqual(['/health'])
  })

  it('draws the computers, the choices and the folders from the reads, with no Save bar', async () => {
    answer()
    renderSection()
    const host = within(await screen.findByTestId('host-abcdef1234567890'))
    expect(host.getByText('laptop')).toBeInTheDocument()
    expect(host.getByText('not running')).toBeInTheDocument()
    expect(host.getByText('abcdef12')).toBeInTheDocument()
    expect(screen.getByText(/start it with make cli-host/)).toBeInTheDocument()
    expect(radio('permission-mode-edits').checked).toBe(true)
    expect(radio('default-folder-sessions').checked).toBe(true)
    expect(screen.getByTestId('projects-folder-state')).toHaveTextContent('/Users/me/Development — mounted')
    expect(screen.getByTestId('projects-env-lines')).toHaveTextContent('LOCAL_PROJECTS_DIR=/Users/me/Development')
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
  })

  it('shows the failed card with Retry when the computers did not load, never an empty list; Retry reads again', async () => {
    answer({ hosts: () => Promise.reject(new Error('offline')) })
    renderSection()
    expect(await screen.findByText('Session mode did not load')).toBeInTheDocument()
    expect(screen.queryByText('No computer paired yet.')).toBeNull()
    expect(screen.queryByTestId('permission-mode')).toBeNull()
    answer()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('host-abcdef1234567890')).toBeInTheDocument()
  })

  it('draws each choice in words when read-only: no radio, no pairing button', async () => {
    answer()
    await renderOpen(true)
    expect(within(await screen.findByTestId('permission-mode')).getByTestId('setting-row-value')).toHaveTextContent('Edit automatically')
    expect(within(screen.getByTestId('default-folder')).getByTestId('setting-row-value')).toHaveTextContent('A fresh folder per ticket')
    expect(screen.queryByRole('radio')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Get a pairing code' })).toBeNull()
  })
})

describe('Settings → Session mode, the cards that open and close (PRD-315 1.15)', () => {
  const CARDS = ['session-hosts', 'session-connect', 'permission-mode', 'default-folder']
  const TWO_HOSTS = [...HOSTS, { id: 'fedcba0987654321', name: 'studio', status: 'paired', online: true }]
  const header = (card: string) => within(screen.getByTestId(card)).getAllByRole('button')[0]
  const openStates = () => CARDS.map((card) => header(card).getAttribute('aria-expanded'))
  const summaryOf = (card: string) => within(screen.getByTestId(card)).getByTestId('card-summary').textContent

  it('starts closed with a paired computer, each card saying its value; the state stays open', async () => {
    answer({ hosts: async () => ({ hosts: TWO_HOSTS }) })
    renderSection()
    await screen.findByTestId('session-hosts')
    expect(openStates()).toEqual(['false', 'false', 'false', 'false'])
    expect(CARDS.map(summaryOf)).toEqual([
      '2 paired, 1 online', 'Get a pairing code', 'Edit automatically', 'A fresh folder per ticket',
    ])
    expect(within(screen.getByTestId('session-mode-state')).queryByRole('button')).toBeNull()
  })

  it('starts with the way to pair a computer open while none is paired, a code given out included', async () => {
    answer({ hosts: async () => ({ hosts: [{ ...HOSTS[0], status: 'pending' }] }) })
    renderSection()
    expect(await screen.findByRole('button', { name: 'Get a pairing code' })).toBeInTheDocument()
    expect(openStates()).toEqual(['false', 'true', 'false', 'false'])
    expect(summaryOf('session-hosts')).toBe('No computer paired yet')
  })

  it('comes back as it was left (PRD-315 1.10)', async () => {
    answer()
    const { unmount } = renderSection()
    await screen.findByTestId('permission-mode')
    fireEvent.click(header('permission-mode'))
    unmount()
    renderSection()
    await screen.findByTestId('permission-mode')
    expect(openStates()).toEqual(['false', 'false', 'true', 'false'])
  })
})

describe('Settings → Session mode, the choices', () => {
  it('saves a permission mode at once with only its field, and says so', async () => {
    answer()
    await renderOpen()
    await act(async () => { fireEvent.click(radio('permission-mode-plan')) })
    expect(puts()).toEqual([['/api/v1/cli-hosts/settings', { method: 'PUT', body: JSON.stringify({ permission_mode: 'plan' }) }]])
    expect(await screen.findByText('Saved')).toBeInTheDocument()
  })

  it('puts the folder choice back and says why when the save is refused', async () => {
    answer({ put: () => Promise.reject(Object.assign(new Error('Only an owner or admin can change this.'), { status: 403 })) })
    await renderOpen()
    await act(async () => { fireEvent.click(radio('default-folder-projects')) })
    expect(puts()[0][1].body).toBe(JSON.stringify({ default_folder: 'projects' }))
    expect(await within(screen.getByTestId('default-folder')).findByRole('alert')).toHaveTextContent('Only an owner or admin can change this.')
    expect(radio('default-folder-sessions').checked).toBe(true)
  })

  it('offers the projects folder only once the stack has one', async () => {
    api.request.mockImplementation((endpoint: string) => {
      if (endpoint === '/health') return Promise.resolve({ cli_runtime_enabled: true })
      if (endpoint === '/api/v1/cli-hosts') return Promise.resolve({ hosts: [] })
      return Promise.resolve({ ...SETTINGS, local_projects_dir: null })
    })
    renderSection()
    expect(await screen.findByText('No computer paired yet.')).toBeInTheDocument()
    expect(radio('default-folder-projects').disabled).toBe(true)
    expect(screen.getByTestId('default-folder-projects')).toHaveTextContent('(set it first)')
  })
})

describe('Settings → Session mode, pairing', () => {
  it('shows the one-time command once a pairing code is issued, with the name given', async () => {
    answer()
    api.post.mockResolvedValue({ host_id: 'h1', code: '123456', expires_at: '', pair_command: 'make cli-host-pair CODE=123456' })
    await renderOpen()
    fireEvent.change(screen.getByRole('textbox', { name: 'Name for this machine (optional)' }), { target: { value: ' studio ' } })
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Get a pairing code' })) })
    expect(api.post).toHaveBeenCalledWith('/api/v1/cli-hosts/pairing-codes', { name: 'studio' })
    expect(await screen.findByTestId('pair-command')).toHaveTextContent('make cli-host-pair CODE=123456')
  })

  it('says why when no code is issued', async () => {
    answer()
    api.post.mockRejectedValue(Object.assign(new Error('Session mode is off on this install.'), { status: 409 }))
    await renderOpen()
    const button = screen.getByRole('button', { name: 'Get a pairing code' })
    await act(async () => { fireEvent.click(button) })
    expect(within(screen.getByTestId('session-connect')).getByRole('alert')).toHaveTextContent('Session mode is off on this install.')
    expect(screen.queryByTestId('pair-command')).toBeNull()
  })
})
