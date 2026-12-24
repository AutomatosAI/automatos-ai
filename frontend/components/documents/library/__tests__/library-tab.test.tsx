/**
 * PRD-315 4.11 — the Library opens on the documents, with the storage as a filter over them. Everything a storage box
 * did is still reached: connect and manage drives, how a drive stands, its folders, choosing one and syncing it, and
 * what went wrong. PRD-315 3.3 — its figures are the server's counts.
 */
import { useState, type ReactNode } from 'react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { BackendDocument } from '../../sections/types'
import type { DocumentActions } from '../../sections/use-document-actions'

const view = vi.hoisted(() => ({ studio: true }))
const cloud = vi.hoisted(() => ({
  drives: [] as Array<Record<string, unknown>>, loading: false, error: null as Error | null, refetch: vi.fn(),
  folders: [] as Array<Record<string, unknown>>, files: [] as Array<Record<string, unknown>>, filesError: null as Error | null, readFiles: vi.fn(),
  sync: vi.fn(), select: vi.fn(),
}))
const server = vi.hoisted(() => ({
  totals: undefined as { total: number; chunks: number; statuses: Record<string, number> } | undefined,
  asked: [] as Array<Record<string, unknown>>, countedFor: [] as unknown[][],
  uploads: { documents: [] as unknown[], loading: false, error: null as Error | null }, retry: vi.fn(),
}))
const toastError = vi.hoisted(() => vi.fn())

vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children?: ReactNode }) => <a href={href} {...rest}>{children}</a>,
}))
vi.mock('sonner', () => ({ toast: { error: toastError, success: vi.fn() } }))
vi.mock('framer-motion', () => ({
  AnimatePresence: ({ children }: { children?: ReactNode }) => <>{children}</>,
  motion: { div: ({ children, onClick }: { children?: ReactNode; onClick?: () => void }) => <div role="presentation" onClick={onClick}>{children}</div> },
}))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => view.studio }))
vi.mock('@/hooks/use-cloud-storage', () => ({
  useCloudConnections: () => ({ data: cloud.drives, isLoading: cloud.loading, error: cloud.error, refetch: cloud.refetch }),
  useCloudFolders: () => ({ data: cloud.folders, isLoading: false, error: null, refetch: vi.fn() }),
  useCloudFiles: () => ({ data: cloud.files, isLoading: false, error: cloud.filesError, refetch: cloud.readFiles }),
  useTriggerSync: () => ({ mutateAsync: cloud.sync }),
  useSelectRootFolder: () => ({ mutateAsync: cloud.select }),
}))
vi.mock('@/hooks/use-document-lists', () => ({
  useDocumentTotals: (...scope: unknown[]) => {
    server.countedFor.push(scope)
    return { data: server.totals }
  },
  useDocumentPages: (query: { firstPage?: unknown[]; synced?: boolean }) => {
    server.asked.push(query)
    const uploadsOnly = query.synced === false
    return {
      documents: uploadsOnly ? server.uploads.documents : query.firstPage ?? [],
      loading: uploadsOnly && server.uploads.loading, error: uploadsOnly ? server.uploads.error : null,
      hasMore: false, loadingMore: false, showMore: vi.fn(), retry: server.retry,
    }
  },
}))
vi.mock('@/hooks/use-teams', () => ({ useBulkUpdateTeamAccess: () => ({ mutateAsync: vi.fn(), isLoading: false }) }))
vi.mock('../../team-multi-select', () => ({ TeamMultiSelect: () => null }))
vi.mock('@/components/theme-host/placement-slot', () => ({
  EMPTY_STATE_MASCOT_SLOT: 'empty-state.mascot@1', usePlacementBase: () => ({}), PlacementSlot: ({ fallback }: { fallback: ReactNode }) => fallback,
}))

import { DocumentsLibraryTab } from '../../sections/documents-library-tab'
import { ALL_STORAGE } from '../storage-sources'

const HELD: BackendDocument[] = [
  { id: 1, filename: 'prices.pdf', created_by: 'user_1' },
  { id: 2, filename: 'terms.pdf', created_by: 'cloud_sync_DROPBOX' },
]
const GOOGLE = { id: 7, app_name: 'GOOGLEDRIVE', status: 'active', sync_enabled: true, total_documents_synced: 12, root_folder_path: '/Contracts' }
const DROPBOX = { id: 8, app_name: 'DROPBOX', status: 'active', sync_enabled: true, total_documents_synced: 0 }

/** The tab with its filter held above it, as the section holds it. */
function Library({ team = null, documents = HELD, start = ALL_STORAGE }: { team?: string | null; documents?: BackendDocument[]; start?: string }) {
  const [storage, setStorage] = useState(start)
  const actions = { showDetails: vi.fn(), askDelete: vi.fn() } as unknown as DocumentActions
  return (
    <DocumentsLibraryTab
      documents={documents} team={team} storage={storage} onStorageChange={setStorage} actions={actions} onOpenUpload={vi.fn()} canEdit
    />
  )
}

const filter = () => screen.getByRole('group', { name: 'Where documents are stored' })
const choices = () => Array.from(filter().querySelectorAll('button'), (button) => button.textContent)
const chosen = () => Array.from(filter().querySelectorAll('button[aria-pressed="true"]'), (button) => button.textContent)
const choose = (name: string) => fireEvent.click(screen.getByRole('button', { name }))
const listed = () => screen.queryAllByTestId('library-document').map((row) => row.querySelector('button[title]')?.textContent)

beforeEach(() => {
  localStorage.clear()
  view.studio = true
  Object.assign(cloud, {
    drives: [GOOGLE, DROPBOX], loading: false, error: null, refetch: vi.fn(), folders: [], files: [], filesError: null, readFiles: vi.fn(),
    sync: vi.fn().mockResolvedValue({ job_id: 3, status: 'completed', message: 'Sync completed' }), select: vi.fn().mockResolvedValue(undefined),
  })
  Object.assign(server, {
    totals: { total: 2, chunks: 9, statuses: { processed: 2 } }, asked: [], countedFor: [],
    uploads: { documents: [HELD[0]], loading: false, error: null }, retry: vi.fn(),
  })
  toastError.mockReset()
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the Library opens on the documents', () => {
  it.each([['Studio', true], ['Classic', false]] as const)('%s: every document, with the storages as a filter over them', (_style, studio) => {
    view.studio = studio
    render(<Library team="sales" />)
    expect(listed()).toEqual(['prices.pdf', 'terms.pdf'])
    expect(choices()).toEqual(['All documents', 'Automatos storage', 'Google Drive', 'Dropbox'])
    expect(chosen()).toEqual(['All documents'])
    expect(server.asked[0]).toMatchObject({ team: 'sales', synced: undefined, firstPage: HELD })
    expect(server.countedFor).toContainEqual(['sales', undefined])
  })

  it('Automatos storage lists only what is kept there, asked of the server, and has its own count', () => {
    render(<Library />)
    server.totals = { total: 1, chunks: 4, statuses: { processed: 1 } }
    choose('Automatos storage')
    expect(chosen()).toEqual(['Automatos storage'])
    expect(listed()).toEqual(['prices.pdf'])
    expect(screen.getByText('Documents (1)')).toBeInTheDocument()
    expect(server.asked[server.asked.length - 1]).toMatchObject({ synced: false, firstPage: undefined })
    expect(server.countedFor[server.countedFor.length - 1]).toEqual([null, false])
  })

  it('says when that list is being read, and when it could not be', () => {
    server.uploads = { documents: [], loading: true, error: null }
    render(<Library start="automatos" />)
    expect(screen.getByRole('status', { name: 'Loading documents' })).toBeInTheDocument()
    cleanup()
    server.uploads = { documents: [], loading: false, error: new Error('The server did not answer') }
    render(<Library start="automatos" />)
    expect(screen.getByRole('alert')).toHaveTextContent('The server did not answer')
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(server.retry).toHaveBeenCalledTimes(1)
  })
})

describe('what a storage box did', () => {
  it('connects the first drive in Tools, and manages those there are', () => {
    cloud.drives = []
    render(<Library />)
    expect(choices()).toEqual(['All documents', 'Automatos storage'])
    expect(screen.getByRole('link', { name: 'Connect a drive' })).toHaveAttribute('href', '/tools')
    cleanup()
    cloud.drives = [GOOGLE]
    render(<Library />)
    expect(screen.getByRole('link', { name: 'Manage drives' })).toHaveAttribute('href', '/tools')
  })

  it('says when the drives are being read or could not be, with the documents still on screen', () => {
    Object.assign(cloud, { drives: [], loading: true })
    render(<Library />)
    expect(screen.getByRole('status')).toHaveTextContent('Checking your drives')
    expect(screen.queryByRole('link', { name: 'Connect a drive' })).toBeNull()
    expect(listed()).toHaveLength(2)
    cleanup()
    Object.assign(cloud, { loading: false, error: new Error('Gateway timeout') })
    render(<Library />)
    expect(screen.getByRole('alert')).toHaveTextContent('Could not read your connected drives: Gateway timeout')
    expect(listed()).toHaveLength(2)
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(cloud.refetch).toHaveBeenCalledTimes(1)
  })

  it('a drive shows how it stands and its own folder, in place of the list, and syncs it', async () => {
    cloud.files = [
      { external_file_id: 'a', name: 'signed.pdf', path: '/Contracts/signed.pdf', is_synced: true, sync_status: 'synced', chunk_count: 5 },
      { external_file_id: 'b', name: 'locked.pdf', path: '/Contracts/locked.pdf', is_synced: false, sync_status: 'error', sync_error: 'Password protected', chunk_count: 0 },
    ]
    render(<Library />)
    choose('Google Drive')
    expect(chosen()).toEqual(['Google Drive'])
    expect(listed()).toEqual([])
    expect(screen.getByRole('heading', { name: 'Google Drive' })).toBeInTheDocument()
    expect(screen.getByText('12 documents synced · From /Contracts · Not synced yet')).toBeInTheDocument()
    expect(screen.getByText('signed.pdf')).toBeInTheDocument()
    expect(screen.getByTitle('Password protected')).toHaveTextContent('Error')
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Sync Folder' })) })
    expect(cloud.sync).toHaveBeenCalledWith(7)
    expect(toastError).not.toHaveBeenCalled()
    choose('All documents')
    expect(listed()).toEqual(['prices.pdf', 'terms.pdf'])
  })

  it('a drive with no folder chosen takes one, and can then be synced', async () => {
    cloud.folders = [{ name: 'Policies', path: '/Policies', has_children: false }]
    render(<Library start="drive-8" />)
    expect(screen.getByRole('button', { name: 'Select Folder First' })).toBeDisabled()
    fireEvent.click(screen.getByText('Policies'))
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /Set "Policies" as Root Folder/ })) })
    expect(cloud.select).toHaveBeenCalledWith({ connectionId: 8, rootFolderPath: '/Policies' })
    await waitFor(() => expect(screen.getByRole('button', { name: 'Sync Folder' })).toBeEnabled())
    expect(screen.getByText('0 documents synced · From /Policies · Not synced yet')).toBeInTheDocument()
  })

  it('tells the person when a sync or the read of a drive fails', async () => {
    cloud.sync = vi.fn().mockRejectedValue(new Error('network'))
    cloud.filesError = new Error('The connection has expired')
    render(<Library start="drive-7" />)
    expect(screen.getByRole('alert')).toHaveTextContent('The connection has expired')
    expect(screen.queryByText('No files in this folder')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(cloud.readFiles).toHaveBeenCalledTimes(1)
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Sync Folder' })) })
    expect(toastError).toHaveBeenCalledWith('Could not sync Google Drive. Try again.')
  })

  it('tells the person when the server answers that the sync failed', async () => {
    cloud.sync = vi.fn().mockResolvedValue({ job_id: 3, status: 'failed', message: 'The connection has expired' })
    render(<Library start="drive-7" />)
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Sync Folder' })) })
    expect(toastError).toHaveBeenCalledWith('Could not sync Google Drive. Try again.')
  })

  it('a drive that is no longer connected gives way to every document', () => {
    cloud.drives = [GOOGLE]
    render(<Library start="drive-8" />)
    expect(chosen()).toEqual(['All documents'])
    expect(listed()).toHaveLength(2)
  })
})
