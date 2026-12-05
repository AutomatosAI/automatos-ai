/**
 * PRD-270 US-270-05b, PRD-293 US-411 — Settings → Cloud sync on the section frame (§5.5, K18). The section shows
 * the URL in use, the themes and items held, how to turn it off, and beside them the last success, check and
 * error, the last Sync's counts and Sync now (the Marketplace header's mutation and toast); it says plainly when
 * the Sync is off. A status that never answered is the failed card with Retry and the server's sentence; nothing
 * is a setting, so there is never a Save bar. Read-only draws no Sync now. Settings has the section Cloud sync
 * (PRD-293 §4.1, a Platform section) on the local edition only, for the operator who is an owner or admin while
 * the status says the Sync is on; the hosted edition and a member never have it and ask nothing.
 *
 * The section list is read through the person Settings builds (components/settings/shell/
 * use-settings-person.ts) and the sections it gives them (lib/settings/sections.ts). `@clerk/nextjs`
 * is the double sync-button.test.tsx uses (the error words come from lib/theme-host/api.ts, which
 * imports it).
 */
import type { ReactElement } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))
const edition = vi.hoisted(() => ({ local: true }))
const workspace = vi.hoisted(() => ({ role: 'owner' as string }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/auth-edition', () => ({
  get isLocal() {
    return edition.local
  },
  get isSaaS() {
    return !edition.local
  },
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: workspace.role } }),
}))
vi.mock('@/contexts/ui-style-context', () => ({ useUiStyleOptional: () => null }))
vi.mock('sonner', () => ({ toast }))
vi.mock('@clerk/nextjs', () => ({
  useReverification: (fetcher: (...args: unknown[]) => Promise<unknown>) => fetcher,
}))

vi.mock('next/link', () => ({
  default: ({ href, children }: any) => <a href={href}>{children}</a>,
}))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(''),
  usePathname: () => '/settings/cloud-sync',
}))
vi.mock('@/contexts/role-context', () => ({
  useSystemRole: () => ({ isAdmin: true, systemRole: 'super_admin', isLoading: false }),
}))

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { useSettingsPerson } from '@/components/settings/shell/use-settings-person'
import { cloudSyncKeys } from '@/hooks/use-cloud-sync'
import type { CloudSyncResult, CloudSyncStatus } from '@/lib/marketplace/cloud-sync'
import { settingsSectionsFor } from '@/lib/settings/sections'

import { CloudSyncSection } from '../cloud-sync-section'

/** Settings → Cloud sync, as the shell mounts it for the operator. */
function OperatorCloudSync({ readOnly = false }: { readonly readOnly?: boolean }) {
  return <CloudSyncSection isOperator readOnly={readOnly} />
}

/** A fact row's value, without its label. */
const valueOf = (testId: string) => within(screen.getByTestId(testId)).getByTestId('setting-row-value')

const STATUS_PATH = '/api/marketplace/cloud-sync/status'
const EDITION_PATH = '/api/settings/edition'
const SYNC_PATH = '/api/marketplace/cloud-sync'
const CLOUD_URL = 'https://api.automatos.app'
const TURN_OFF = 'To turn it off, set AUTOMATOS_CLOUD_URL= (empty) in envs/api.local and restart.'

const minutesAgo = (minutes: number) => new Date(Date.now() - minutes * 60_000).toISOString()

function status(overrides: Partial<CloudSyncStatus> = {}): CloudSyncStatus {
  return {
    enabled: true,
    cloudUrl: CLOUD_URL,
    lastAttemptAt: null,
    lastSuccessAt: null,
    lastError: null,
    generatedAt: null,
    counts: { new: 0, updated: 0, unchanged: 0, refused: 0 },
    themes: 0,
    items: { agent: 0, playbook: 0, package: 0, plugin: 0 },
    stale: true,
    ...overrides,
  }
}

/** The server's edition answer (`GET /api/settings/edition`), as orchestrator/api/settings_overview.py gives it. */
function editionAnswer() {
  return edition.local
    ? {
      edition: 'local', sign_in: 'none', billing: false, session_mode: true, cloud_sync: true,
      profile_editable: true, multi_person: false, developer: false,
    }
    : {
      edition: 'saas', sign_in: 'clerk', billing: true, session_mode: false, cloud_sync: false,
      profile_editable: false, multi_person: true, developer: true,
    }
}

/** Answers each read by its path: the edition, else the status the test gives. */
function answerByPath(statusAnswer: () => Promise<unknown>) {
  api.get.mockImplementation((path: string) => (path === EDITION_PATH ? Promise.resolve(editionAnswer()) : statusAnswer()))
}

/** The status calls only: the edition read is the page's, not the section's. */
const statusCalls = () => api.get.mock.calls.filter(([path]) => path !== EDITION_PATH)

function renderWithClient(ui: ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
  return client
}

/** The sections Settings gives the person, as Settings decides them, once the person is known. */
function SettingsSectionLabels() {
  const person = useSettingsPerson()
  if (person === null) return <p data-testid="settings-person-pending" />
  return (
    <ul aria-label="sections">
      {settingsSectionsFor(person).map(({ section }) => <li key={section.id}>{section.label}</li>)}
    </ul>
  )
}

const sectionLabels = () => screen.getAllByRole('listitem').map((item) => item.textContent ?? '')
const settle = () => new Promise((resolve) => setTimeout(resolve, 0))

beforeEach(() => {
  vi.clearAllMocks()
  edition.local = true
  workspace.role = 'owner'
  answerByPath(() => Promise.resolve(status()))
})

describe('Settings → Cloud sync', () => {
  it('shows the facts from the status: the URL in use, the last Sync, its counts and the themes held', async () => {
    api.get.mockResolvedValue(
      status({
        lastSuccessAt: minutesAgo(2),
        lastAttemptAt: minutesAgo(1),
        lastError: 'Automatos Cloud did not answer in time.',
        counts: { new: 2, updated: 1, unchanged: 5, refused: 0 },
        themes: 3,
        stale: false,
      }),
    )
    renderWithClient(<OperatorCloudSync />)

    await screen.findByTestId('automatos-cloud-url')
    expect(valueOf('automatos-cloud-url')).toHaveTextContent(CLOUD_URL)
    expect(screen.getByTestId('automatos-cloud-success')).toHaveTextContent('2m ago')
    expect(screen.getByTestId('automatos-cloud-attempt')).toHaveTextContent('1m ago')
    expect(screen.getByTestId('automatos-cloud-error')).toHaveTextContent('Automatos Cloud did not answer in time.')
    expect(screen.getByTestId('automatos-cloud-counts')).toHaveTextContent('2 new, 1 updated, 5 unchanged, 0 refused')
    expect(valueOf('automatos-cloud-themes')).toHaveTextContent(/^3$/)
    expect(screen.getByTestId('automatos-cloud-turn-off')).toHaveTextContent(TURN_OFF)
    expect(screen.getByRole('button', { name: 'Sync now' })).toBeEnabled()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
    expect(api.get).toHaveBeenCalledWith(STATUS_PATH)
  })

  it('shows the failed card with the server’s sentence and Retry when the status never answered; Retry reads again', async () => {
    api.get.mockRejectedValueOnce(Object.assign(new Error('HTTP 503'), { body: { detail: 'Try again shortly.' } }))
    renderWithClient(<OperatorCloudSync />)

    expect(await screen.findByText('Cloud sync did not load')).toBeInTheDocument()
    expect(screen.getByText('Nothing was changed. Try again shortly. Themes and items already synced stay as they are.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Sync now' })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByRole('button', { name: 'Sync now' })).toBeEnabled()
    expect(api.get).toHaveBeenCalledTimes(2)
  })

  it('draws the facts and no Sync now for a person who may only read', async () => {
    renderWithClient(<OperatorCloudSync readOnly />)

    expect(await screen.findByTestId('automatos-cloud-success')).toHaveTextContent('never')
    expect(screen.queryByRole('button', { name: 'Sync now' })).not.toBeInTheDocument()
  })

  it('says never and none before any Sync, and renders the error as text', async () => {
    const error = 'The catalogue answered 404. <b>Try again</b> later.'
    api.get.mockResolvedValue(status({ lastError: error }))
    renderWithClient(<OperatorCloudSync />)

    const line = await screen.findByTestId('automatos-cloud-error')
    expect(line).toHaveTextContent(error)
    expect(line.querySelector('b')).toBeNull()
    expect(screen.getByTestId('automatos-cloud-success')).toHaveTextContent('never')
    expect(screen.getByTestId('automatos-cloud-counts')).toHaveTextContent(/^Not synced yet$/)
    expect(valueOf('automatos-cloud-themes')).toHaveTextContent(/^0$/)
  })

  it('keeps the facts and Sync now when a re-read of the status fails', async () => {
    const client = renderWithClient(<OperatorCloudSync />)
    expect(await screen.findByRole('button', { name: 'Sync now' })).toBeEnabled()

    api.get.mockRejectedValueOnce(Object.assign(new Error('HTTP 503'), { body: { detail: 'Try again shortly.' } }))
    await act(() => client.refetchQueries({ queryKey: cloudSyncKeys.status('ws-1') }))

    await waitFor(() => expect(client.getQueryState(cloudSyncKeys.status('ws-1'))?.status).toBe('error'))
    expect(screen.getByRole('button', { name: 'Sync now' })).toBeEnabled()
    expect(screen.getByTestId('automatos-cloud-url')).toHaveTextContent(CLOUD_URL)
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('names the agents, Playbooks, packages and plugins held here, a type with none left out, or none', async () => {
    api.get.mockResolvedValue(status({ lastSuccessAt: minutesAgo(2), themes: 3, items: { agent: 2, playbook: 0, package: 1, plugin: 1 } }))
    const { unmount } = render(<QueryClientProvider client={new QueryClient()}><OperatorCloudSync /></QueryClientProvider>)
    await screen.findByTestId('automatos-cloud-items')
    expect(valueOf('automatos-cloud-items')).toHaveTextContent(/^2 agents, 1 package, 1 plugin$/)
    unmount()

    api.get.mockResolvedValue(status({ lastSuccessAt: minutesAgo(2), themes: 3 }))
    renderWithClient(<OperatorCloudSync />)
    await screen.findByTestId('automatos-cloud-items')
    expect(valueOf('automatos-cloud-items')).toHaveTextContent(/^none$/)
  })

  it('Sync now posts once, is disabled with a spinner while it runs, then shows the toast and the new facts', async () => {
    let answer: (value: CloudSyncResult) => void = () => {}
    api.post.mockReturnValue(new Promise<CloudSyncResult>((resolve) => { answer = resolve }))
    renderWithClient(<OperatorCloudSync />)

    fireEvent.click(await screen.findByRole('button', { name: 'Sync now' }))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Sync now' })).toBeDisabled())
    expect(screen.getByTestId('automatos-cloud-spinner')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Sync now' }))

    answer({
      counts: { new: 2, updated: 1, unchanged: 0, refused: 0 },
      updatesApplied: 0,
      updatesFailed: 0,
      status: status({ lastSuccessAt: new Date().toISOString(), themes: 3, counts: { new: 2, updated: 1, unchanged: 0, refused: 0 } }),
    })

    await waitFor(() => expect(toast.success).toHaveBeenCalledWith('2 new, 1 updated from Automatos Cloud'))
    expect(api.post).toHaveBeenCalledTimes(1)
    expect(api.post).toHaveBeenCalledWith(SYNC_PATH)
    await waitFor(() => expect(valueOf('automatos-cloud-themes')).toHaveTextContent(/^3$/))
    expect(screen.getByTestId('automatos-cloud-success')).toHaveTextContent('just now')
    await waitFor(() => expect(screen.getByRole('button', { name: 'Sync now' })).toBeEnabled())
    expect(screen.queryByTestId('automatos-cloud-spinner')).not.toBeInTheDocument()
  })

  it('says plainly when the Sync is off, and offers no Sync now', async () => {
    api.get.mockResolvedValue(status({ enabled: false, cloudUrl: null }))
    renderWithClient(<OperatorCloudSync />)

    expect(await screen.findByTestId('automatos-cloud-off')).toHaveTextContent(
      'Sync with Automatos Cloud is off on this install: AUTOMATOS_CLOUD_URL is empty.',
    )
    expect(screen.queryByRole('button', { name: 'Sync now' })).not.toBeInTheDocument()
    expect(screen.queryByTestId('automatos-cloud-turn-off')).not.toBeInTheDocument()
  })

  it('renders nothing and asks nothing for a member or on the hosted edition', async () => {
    workspace.role = 'member'
    const { unmount } = render(<QueryClientProvider client={new QueryClient()}><OperatorCloudSync /></QueryClientProvider>)
    await settle()
    expect(screen.queryByTestId('automatos-cloud')).not.toBeInTheDocument()
    unmount()

    workspace.role = 'owner'
    edition.local = false
    renderWithClient(<OperatorCloudSync />)
    await settle()
    expect(screen.queryByTestId('automatos-cloud')).not.toBeInTheDocument()
    expect(api.get).not.toHaveBeenCalled()
  })
})

describe('Cloud sync in Settings (PRD-293 §4.1)', () => {
  it.each(['owner', 'admin'])('a local %s, the operator, has Cloud sync while the Sync is on', async (role) => {
    workspace.role = role
    renderWithClient(<SettingsSectionLabels />)

    await waitFor(() => expect(sectionLabels()).toContain('Cloud sync'))
    expect(sectionLabels().indexOf('Cloud sync')).toBe(sectionLabels().indexOf('Session mode') + 1)
    expect(api.get).toHaveBeenCalledWith(STATUS_PATH)
  })

  it('waits for the Sync status before saying which sections there are', async () => {
    // The edition answers; only the status is still out.
    answerByPath(() => new Promise(() => undefined))
    renderWithClient(<SettingsSectionLabels />)

    await settle()
    expect(screen.getByTestId('settings-person-pending')).toBeInTheDocument()
    expect(screen.queryAllByRole('listitem')).toEqual([])
  })

  it.each(['member', 'viewer'])('a local %s never has it, and nothing is asked', async (role) => {
    workspace.role = role
    renderWithClient(<SettingsSectionLabels />)

    await waitFor(() => expect(sectionLabels()).toContain('Profile'))
    expect(sectionLabels()).not.toContain('Cloud sync')
    expect(statusCalls()).toEqual([])
  })

  it('the hosted edition never has it, and asks nothing', async () => {
    edition.local = false
    renderWithClient(<SettingsSectionLabels />)

    await waitFor(() => expect(sectionLabels()).toContain('Billing'))
    expect(sectionLabels()).not.toContain('Cloud sync')
    expect(statusCalls()).toEqual([])
  })

  it('AUTOMATOS_CLOUD_URL= (empty) leaves it out, with the Marketplace button', async () => {
    answerByPath(() => Promise.resolve(status({ enabled: false, cloudUrl: null })))
    renderWithClient(<SettingsSectionLabels />)

    await waitFor(() => expect(api.get).toHaveBeenCalledWith(STATUS_PATH))
    await waitFor(() => expect(sectionLabels()).toContain('Profile'))
    expect(sectionLabels()).not.toContain('Cloud sync')
  })
})
