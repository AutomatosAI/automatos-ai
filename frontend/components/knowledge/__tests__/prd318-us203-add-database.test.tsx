/**
 * PRD-318 US-203 — Add a database in one place:
 *  - 203.1: Inline PostgreSQL/MySQL sign-in creation inside AddDatabaseModal, preserving typed form state.
 *  - 203.2: Database dialect follows the chosen or newly created credential; manual dialect switch clears stale test results.
 *  - 203.3: Only PostgreSQL and MySQL credentials are offered (never Redis, MongoDB, or "db" name matches),
 *           and every row displays the credential type's name (never "()").
 *  - 203.4: Server error reason is surfaced on create failure (never generic "Failed to create database source").
 *  - 203.5: Credential rows are never logged via console.log.
 *  - 203.6 (D8): DatabaseSection + DocumentManagement gate Add database to owners/admins, fail closed when
 *                workspace is null, and render nothing while loading.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const mocks = vi.hoisted(() => ({
  listCredentials: vi.fn(),
  listCredentialTypes: vi.fn(),
  createCredential: vi.fn(),
  apiRequest: vi.fn(),
  toastSuccess: vi.fn(),
  toastError: vi.fn(),
  workspace: { id: 'ws-1', role: 'owner' } as { id: string; role: 'owner' | 'admin' | 'editor' | 'viewer' | 'member' } | null,
  workspaceLoading: false,
}))

vi.mock('sonner', () => ({
  toast: Object.assign(vi.fn(), { success: mocks.toastSuccess, error: mocks.toastError }),
}))
vi.mock('@/lib/api/credentials', () => ({
  listCredentials: mocks.listCredentials,
  listCredentialTypes: mocks.listCredentialTypes,
  createCredential: mocks.createCredential,
}))
vi.mock('@/components/shared/credentials/use-credential-requests', () => ({
  useCredentialRequests: () => ({ create: mocks.createCredential }),
}))
vi.mock('@/lib/api-client', () => ({
  default: { request: mocks.apiRequest },
  apiClient: { request: mocks.apiRequest },
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({
    workspace: mocks.workspace,
    isLoading: mocks.workspaceLoading,
    canEdit: mocks.workspace ? mocks.workspace.role !== 'viewer' : true,
  }),
}))
vi.mock('@/hooks/use-database-knowledge', () => ({
  useDatabaseKnowledge: () => ({
    sources: [],
    templates: [],
    loading: false,
    deleteSource: vi.fn(),
    syncSchema: vi.fn(),
    getSchemaMetadata: vi.fn(),
    fetchSources: vi.fn(),
  }),
}))
vi.mock('@/components/documents/sections/database-tabs', () => ({
  DATABASE_TAB_IDS: ['explorer'],
  DEFAULT_DATABASE_TAB: 'explorer',
  DatabaseTabs: () => <div data-testid="database-tabs" />,
}))

import { AddDatabaseModal } from '@/components/knowledge/AddDatabaseModal'
import { DatabaseSection } from '@/components/documents/sections/database-section'
import {
  credentialTypeLabel,
  dialectForCredential,
  filterDatabaseCredentials,
} from '@/components/knowledge/database-credential-helpers'
import type { Credential } from '@/lib/api/credentials'

function cred(overrides: Partial<Credential>): Credential {
  return {
    id: 1,
    name: 'Default',
    credential_type_id: 4,
    credential_type_name: 'postgres_credentials',
    credential_type_display_name: 'PostgreSQL',
    environment: 'production',
    description: null,
    tags: [],
    is_active: true,
    expires_at: null,
    last_tested: null,
    test_status: null,
    test_message: null,
    created_by: null,
    created_at: '2026-12-23T00:00:00Z',
    updated_at: '2026-12-23T00:00:00Z',
    has_credentials: true,
    field_names: [],
    ...overrides,
  }
}

function renderWithClient(ui: React.ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
}

function renderModal(onSuccess = vi.fn(), onClose = vi.fn()) {
  return {
    onSuccess,
    onClose,
    ...renderWithClient(<AddDatabaseModal isOpen onClose={onClose} onSuccess={onSuccess} />),
  }
}

beforeEach(() => {
  if (!HTMLElement.prototype.scrollIntoView) {
    HTMLElement.prototype.scrollIntoView = vi.fn()
  }
  if (!HTMLElement.prototype.hasPointerCapture) {
    HTMLElement.prototype.hasPointerCapture = () => false
  }
  mocks.listCredentials.mockReset().mockResolvedValue([])
  mocks.listCredentialTypes.mockReset().mockResolvedValue([
    { id: 4, name: 'postgres_credentials', display_name: 'PostgreSQL' },
    { id: 5, name: 'mysql_credentials', display_name: 'MySQL' },
  ])
  mocks.createCredential.mockReset()
  mocks.apiRequest.mockReset()
  mocks.toastSuccess.mockReset()
  mocks.toastError.mockReset()
  mocks.workspace = { id: 'ws-1', role: 'owner' }
  mocks.workspaceLoading = false
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('database credential filtering and labels (US-203.2, US-203.3)', () => {
  it('offers only PostgreSQL and MySQL credentials, never Redis, MongoDB, or "db" name matches', () => {
    const items = [
      cred({ id: 1, name: 'Prod PG', credential_type_name: 'postgres_credentials', credential_type_display_name: 'PostgreSQL' }),
      cred({ id: 2, name: 'Analytics MySQL', credential_type_name: 'mySql', credential_type_display_name: 'MySQL' }),
      cred({ id: 3, name: 'Cache Redis', credential_type_name: 'redis', credential_type_display_name: 'Redis' }),
      cred({ id: 4, name: 'Docs Mongo', credential_type_name: 'mongoDb', credential_type_display_name: 'MongoDB' }),
      cred({ id: 5, name: 'My DB helper key', credential_type_name: 'httpHeaderAuth', credential_type_display_name: 'Header Auth' }),
    ]

    const kept = filterDatabaseCredentials(items)
    expect(kept.map((c) => c.id)).toEqual([1, 2])
    expect(dialectForCredential(kept[0])).toBe('postgresql')
    expect(dialectForCredential(kept[1])).toBe('mysql')
    expect(credentialTypeLabel(kept[0])).toBe('PostgreSQL')
    expect(credentialTypeLabel(cred({ credential_type_name: 'mysql_credentials', credential_type_display_name: '' }))).toBe('MySQL')
  })
})

describe('AddDatabaseModal end-to-end (PRD-318 US-203)', () => {
  it('from an empty workspace, an admin creates a MySQL sign-in inline, survives a failed test, surfaces create errors, and finishes without leaving', async () => {
    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => undefined)
    mocks.listCredentials.mockResolvedValue([])
    mocks.createCredential.mockResolvedValue(
      cred({
        id: 42,
        name: 'Orders MySQL',
        credential_type_id: 5,
        credential_type_name: 'mysql_credentials',
        credential_type_display_name: 'MySQL',
      }),
    )

    const { onSuccess } = renderModal()
    await waitFor(() => expect(mocks.listCredentials).toHaveBeenCalledTimes(1))
    expect(logSpy).not.toHaveBeenCalled()
    expect(screen.queryByText(/Settings → Credentials first/i)).toBeNull()
    expect(screen.getByText(/No PostgreSQL or MySQL sign-ins yet/i)).toBeInTheDocument()

    // Type source details BEFORE creating the credential inline.
    fireEvent.change(screen.getByLabelText('Source Name'), { target: { value: 'Orders DB' } })
    fireEvent.change(screen.getByLabelText('Description (Optional)'), { target: { value: 'Production orders' } })
    fireEvent.click(screen.getByLabelText('Include table statistics'))

    // Open inline credential creator inside the dialog.
    fireEvent.click(screen.getAllByRole('button', { name: /New sign-in/i })[0])
    fireEvent.change(screen.getByLabelText('New credential database kind'), { target: { value: 'mysql' } })
    expect((screen.getByLabelText('Database port') as HTMLInputElement).value).toBe('3306')
    fireEvent.change(screen.getByLabelText('New credential name'), { target: { value: 'Orders MySQL' } })
    fireEvent.change(screen.getByLabelText('Database host'), { target: { value: 'mysql.internal' } })
    fireEvent.change(screen.getByLabelText('Database name'), { target: { value: 'orders' } })
    fireEvent.change(screen.getByLabelText('Database user'), { target: { value: 'readonly' } })
    fireEvent.change(screen.getByLabelText('Database password'), { target: { value: 's3cr3t' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save credential' }))

    await waitFor(() => expect(mocks.createCredential).toHaveBeenCalledWith({
      name: 'Orders MySQL',
      credential_type_id: 5,
      source_kind: 'internal_encrypted',
      credential_data: {
        host: 'mysql.internal',
        port: 3306,
        database: 'orders',
        user: 'readonly',
        password: 's3cr3t',
        ssl_enabled: false,
      },
    }))

    // Inline form closes, typed form fields stayed intact, and dialect followed MySQL.
    await waitFor(() => expect(screen.queryByTestId('inline-create-db-credential')).toBeNull())
    expect((screen.getByLabelText('Source Name') as HTMLInputElement).value).toBe('Orders DB')
    expect((screen.getByLabelText('Description (Optional)') as HTMLInputElement).value).toBe('Production orders')
    expect((screen.getByLabelText('Include table statistics') as HTMLInputElement).checked).toBe(false)
    expect(screen.getByLabelText('Database credential')).toHaveTextContent('Orders MySQL (MySQL)')
    expect(screen.getByLabelText('Database dialect')).toHaveTextContent('MySQL')

    // Move to Step 2 and fail Test Connection once: form must stay intact.
    fireEvent.click(screen.getByRole('button', { name: 'Next: Test Connection' }))
    mocks.apiRequest.mockResolvedValueOnce({ success: false, message: 'Connection refused on port 3306' })
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }))

    expect(await screen.findByText('Connection refused on port 3306')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Create & Introspect' })).toBeDisabled()

    // Navigate Back and confirm every field is still intact.
    fireEvent.click(screen.getByRole('button', { name: 'Back' }))
    expect((screen.getByLabelText('Source Name') as HTMLInputElement).value).toBe('Orders DB')
    expect((screen.getByLabelText('Description (Optional)') as HTMLInputElement).value).toBe('Production orders')
    expect((screen.getByLabelText('Include table statistics') as HTMLInputElement).checked).toBe(false)
    expect(screen.getByLabelText('Database dialect')).toHaveTextContent('MySQL')

    // Forward to Step 2, Test succeeds, Create fails first with server reason (203.4).
    fireEvent.click(screen.getByRole('button', { name: 'Next: Test Connection' }))
    mocks.apiRequest.mockResolvedValueOnce({ success: true, message: 'Connected to MySQL' })
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }))
    expect(await screen.findByText('Connected to MySQL')).toBeInTheDocument()

    mocks.apiRequest.mockRejectedValueOnce(new Error("A database source named 'Orders DB' already exists"))
    fireEvent.click(screen.getByRole('button', { name: 'Create & Introspect' }))

    expect(await screen.findByText("A database source named 'Orders DB' already exists")).toBeInTheDocument()
    expect(mocks.toastError).toHaveBeenCalledWith("A database source named 'Orders DB' already exists")
    expect(onSuccess).not.toHaveBeenCalled()

    // Re-running Test clears the stale create error alert.
    mocks.apiRequest.mockResolvedValueOnce({ success: true, message: 'Connected to MySQL' })
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }))
    await waitFor(() => expect(screen.queryByText("A database source named 'Orders DB' already exists")).toBeNull())

    // Retry Create & Introspect -> succeeds with MySQL dialect and preserved options.
    mocks.apiRequest
      .mockResolvedValueOnce({ source_id: 99 })
      .mockResolvedValueOnce({ status: 'ok' })
    fireEvent.click(screen.getByRole('button', { name: 'Create & Introspect' }))

    await waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1))
    expect(mocks.apiRequest).toHaveBeenCalledWith('/api/knowledge/sources/database/', {
      method: 'POST',
      body: JSON.stringify({
        name: 'Orders DB',
        description: 'Production orders',
        credential_id: 42,
        dialect: 'mysql',
        include_samples: true,
        include_stats: false,
        timezone: 'UTC',
      }),
    })
    expect(mocks.apiRequest).toHaveBeenCalledWith('/api/knowledge/sources/database/99/introspect', { method: 'POST' })
    expect(logSpy).not.toHaveBeenCalled()
  })

  it('creates a PostgreSQL credential inline with port 5432 and ssl_mode, and clears stale testResult on manual dialect change', async () => {
    mocks.createCredential.mockResolvedValue(
      cred({
        id: 11,
        name: 'Warehouse PG',
        credential_type_id: 4,
        credential_type_name: 'postgres_credentials',
        credential_type_display_name: 'PostgreSQL',
      }),
    )

    renderModal()
    await waitFor(() => expect(mocks.listCredentials).toHaveBeenCalled())

    fireEvent.change(screen.getByLabelText('Source Name'), { target: { value: 'Warehouse' } })
    fireEvent.click(screen.getAllByRole('button', { name: /New sign-in/i })[0])
    expect((screen.getByLabelText('Database port') as HTMLInputElement).value).toBe('5432')
    fireEvent.change(screen.getByLabelText('New credential name'), { target: { value: 'Warehouse PG' } })
    fireEvent.change(screen.getByLabelText('Database host'), { target: { value: 'pg.internal' } })
    fireEvent.change(screen.getByLabelText('Database name'), { target: { value: 'warehouse' } })
    fireEvent.change(screen.getByLabelText('Database user'), { target: { value: 'analyst' } })
    fireEvent.change(screen.getByLabelText('Database password'), { target: { value: 'pw' } })
    fireEvent.change(screen.getByLabelText('SSL mode'), { target: { value: 'require' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save credential' }))

    await waitFor(() => expect(mocks.createCredential).toHaveBeenCalledWith({
      name: 'Warehouse PG',
      credential_type_id: 4,
      source_kind: 'internal_encrypted',
      credential_data: {
        host: 'pg.internal',
        port: 5432,
        database: 'warehouse',
        user: 'analyst',
        password: 'pw',
        ssl_mode: 'require',
      },
    }))
    await waitFor(() => expect(screen.queryByTestId('inline-create-db-credential')).toBeNull())

    // Test passes on Step 2, then going Back and changing dialect clears the stale passed testResult.
    fireEvent.click(screen.getByRole('button', { name: 'Next: Test Connection' }))
    mocks.apiRequest.mockResolvedValueOnce({ success: true, message: 'OK' })
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Create & Introspect' })).not.toBeDisabled())

    fireEvent.click(screen.getByRole('button', { name: 'Back' }))
    fireEvent.keyDown(screen.getByLabelText('Database dialect'), { key: 'ArrowDown' })
    const mysqlDialect = await screen.findByRole('option', { name: 'MySQL' })
    fireEvent.pointerMove(mysqlDialect)
    fireEvent.pointerDown(mysqlDialect)
    fireEvent.pointerUp(mysqlDialect)
    fireEvent.click(mysqlDialect)
    fireEvent.click(screen.getByRole('button', { name: 'Next: Test Connection' }))
    expect(screen.getByRole('button', { name: 'Create & Introspect' })).toBeDisabled()
  })

  it('filters existing credentials to PostgreSQL/MySQL only with type display names and switches dialect on selection', async () => {
    mocks.listCredentials.mockResolvedValue([
      cred({ id: 1, name: 'Prod PG', credential_type_name: 'postgres_credentials', credential_type_display_name: 'PostgreSQL' }),
      cred({ id: 2, name: 'Shop DB', credential_type_name: 'mySql', credential_type_display_name: 'MySQL' }),
      cred({ id: 3, name: 'Cache Redis', credential_type_name: 'redis', credential_type_display_name: 'Redis' }),
      cred({ id: 4, name: 'Docs Mongo', credential_type_name: 'mongoDb', credential_type_display_name: 'MongoDB' }),
      cred({ id: 5, name: 'My DB helper', credential_type_name: 'httpHeaderAuth', credential_type_display_name: 'Header Auth' }),
    ])

    renderModal()
    await waitFor(() => expect(mocks.listCredentials).toHaveBeenCalled())

    fireEvent.keyDown(screen.getByLabelText('Database credential'), { key: 'ArrowDown' })
    expect(await screen.findByRole('option', { name: 'Prod PG (PostgreSQL)' })).toBeInTheDocument()
    const mysqlOption = screen.getByRole('option', { name: 'Shop DB (MySQL)' })
    expect(mysqlOption).toBeInTheDocument()
    expect(screen.queryByRole('option', { name: /Redis/i })).toBeNull()
    expect(screen.queryByRole('option', { name: /Mongo/i })).toBeNull()
    expect(screen.queryByRole('option', { name: /My DB helper/i })).toBeNull()
    expect(screen.queryByText(/\(\)/)).toBeNull()

    fireEvent.pointerMove(mysqlOption)
    fireEvent.pointerDown(mysqlOption)
    fireEvent.pointerUp(mysqlOption)
    fireEvent.click(mysqlOption)
    expect(screen.getByLabelText('Database dialect')).toHaveTextContent('MySQL')
  })
})

describe('DatabaseSection D8 role wiring (PRD-318 US-203.6)', () => {
  it.each(['owner', 'admin'] as const)('%s sees Add Your First Database', (role) => {
    mocks.workspace = { id: 'ws-1', role }
    renderWithClient(<DatabaseSection adding={false} onAddingChange={vi.fn()} />)
    expect(screen.getByRole('button', { name: 'Add Your First Database' })).toBeInTheDocument()
    expect(screen.queryByText('Ask an owner or admin to add a database.')).toBeNull()
  })

  it.each(['editor', 'viewer', 'member'] as const)('%s sees Ask an owner or admin and no Add button or modal', (role) => {
    mocks.workspace = { id: 'ws-1', role }
    renderWithClient(<DatabaseSection adding onAddingChange={vi.fn()} />)
    expect(screen.queryByRole('button', { name: /Add/ })).toBeNull()
    expect(screen.getByText('Ask an owner or admin to add a database.')).toBeInTheDocument()
    expect(screen.queryByText('Add Database Source')).toBeNull()
  })

  it('fails closed when workspace is null after loading finishes', () => {
    mocks.workspace = null
    mocks.workspaceLoading = false
    renderWithClient(<DatabaseSection adding onAddingChange={vi.fn()} />)
    expect(screen.queryByRole('button', { name: /Add/ })).toBeNull()
    expect(screen.getByText('Ask an owner or admin to add a database.')).toBeInTheDocument()
  })

  it('renders neither Add button nor Ask notice while workspace is loading', () => {
    mocks.workspace = null
    mocks.workspaceLoading = true
    renderWithClient(<DatabaseSection adding onAddingChange={vi.fn()} />)
    expect(screen.queryByRole('button', { name: /Add/ })).toBeNull()
    expect(screen.queryByText('Ask an owner or admin to add a database.')).toBeNull()
  })
})
