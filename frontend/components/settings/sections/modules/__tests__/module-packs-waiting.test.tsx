/**
 * PRD-297 Wave 2 (US-202) — Settings → Modules shows when a module's tool pack is waiting for a
 * workspace credential, both on the list row and inside the opened module's State card.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  get: vi.fn(),
  patch: vi.fn(),
  getModules: vi.fn(),
  getModule: vi.fn(),
  switchModuleOn: vi.fn(),
  switchModuleOff: vi.fn(),
  requestModuleInstall: vi.fn(),
  getModuleRecordTypes: vi.fn(),
  deleteModuleRecords: vi.fn(),
  exportModuleRecords: vi.fn(),
}))
const nav = vi.hoisted(() => ({ search: '' }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: 'owner' } }),
}))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/modules',
  useSearchParams: () => new URLSearchParams(nav.search),
}))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast }))

import { packsWaitingCredentialSentence } from '@/lib/modules/labels'
import { MODULE_ID, moduleRow } from '@/lib/modules/__tests__/module-row-fixture'

import { ModulePackCredentials } from '../module-pack-credentials'
import { openSearch, renderModules } from './modules-fixtures'

const APP_STALE_MS = 60_000

describe('Module tool pack waiting for a credential (PRD-297 US-202)', () => {
  beforeEach(() => {
    nav.search = ''
    vi.clearAllMocks()
    api.getModuleRecordTypes.mockResolvedValue({ types: [] })
    api.get.mockResolvedValue({ connections: [{ id: 42, name: 'Prod Hub Key' }] })
    api.patch.mockResolvedValue({ name: 'modhub', credential_id: 42 })
  })

  it('shows the waiting-for-credential line on the list row and in the opened module state card', async () => {
    const waiting = [{ name: 'modhub', title: 'Module Hub' }]
    const row = moduleRow({
      state: 'on',
      on: { value: true, reason: null },
      packs_waiting_credential: waiting,
    })
    api.getModules.mockResolvedValue([row])

    renderModules()
    const expected = packsWaitingCredentialSentence(waiting)!
    expect(expected).toContain('Module Hub')
    expect(expected).toContain('waiting for a credential')

    await waitFor(() => {
      expect(screen.getByTestId('module-line')).toHaveTextContent(expected)
    })

    // Opened in place: State card also shows the warning note.
    nav.search = openSearch(MODULE_ID)
    renderModules()
    await waitFor(() => {
      expect(screen.getByTestId('module-packs-waiting-credential')).toHaveTextContent(expected)
    })

    // Manager can attach a credential right from the opened module card via PATCH /api/partner-packs/{name}/credential.
    const select = await screen.findByLabelText('Credential for Module Hub')
    await waitFor(() => expect(screen.getByRole('option', { name: 'Prod Hub Key' })).toBeInTheDocument())
    fireEvent.change(select, { target: { value: '42' } })
    fireEvent.click(screen.getByRole('button', { name: 'Attach credential' }))
    await waitFor(() => {
      expect(api.patch).toHaveBeenCalledWith('/api/partner-packs/modhub/credential', { credential_id: 42 })
    })
  })

  it('says so when the credentials did not load, and Retry reads them again', async () => {
    api.getModules.mockResolvedValue([moduleRow({
      state: 'on', on: { value: true, reason: null }, packs_waiting_credential: [{ name: 'modhub', title: 'Module Hub' }],
    })])
    let down = true
    api.get.mockImplementation(async () => {
      if (down) throw new Error('offline')
      return { connections: [{ id: 42, name: 'Prod Hub Key' }] }
    })
    nav.search = openSearch(MODULE_ID)
    renderModules()
    const failed = within(await screen.findByTestId('module-pack-credentials-failed'))
    expect(failed.getByRole('alert')).toHaveTextContent('credentials did not load')
    expect(screen.queryByLabelText('Credential for Module Hub')).toBeNull()
    down = false
    fireEvent.click(failed.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByRole('option', { name: 'Prod Hub Key' })).toBeInTheDocument()
  })

  it('offers a credential added since the module was last open, even within the app’s one-minute staleTime', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { staleTime: APP_STALE_MS, retry: false } } })
    const open = () => render(
      <QueryClientProvider client={client}><ModulePackCredentials packs={[{ name: 'modhub', title: 'Module Hub' }]} /></QueryClientProvider>,
    )
    const first = open()
    await screen.findByRole('option', { name: 'Prod Hub Key' })
    first.unmount()
    api.get.mockResolvedValue({ connections: [{ id: 42, name: 'Prod Hub Key' }, { id: 43, name: 'New Hub Key' }] })
    open()
    expect(await screen.findByRole('option', { name: 'New Hub Key' })).toBeInTheDocument()
  })

  it('shows no waiting note once all packs have credentials', async () => {
    const row = moduleRow({
      state: 'on',
      on: { value: true, reason: null },
      packs_waiting_credential: [],
    })
    api.getModules.mockResolvedValue([row])
    nav.search = openSearch(MODULE_ID)

    renderModules()
    await waitFor(() => {
      expect(screen.getByText(row.description)).toBeInTheDocument()
    })
    expect(screen.queryByTestId('module-packs-waiting-credential')).toBeNull()
  })
})
