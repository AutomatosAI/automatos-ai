/**
 * PRD-273 US-273-08 — Settings → Move workspace UI tests:
 * - Owners and admins only (members see nothing and trigger zero API calls).
 * - Import controls appear ONLY when `capabilities.import_enabled === true` (self-hosted), never on SaaS.
 * - Export flow: category checkboxes (Auto locked on, Board off by default), passphrase validation,
 *   start export, ready download banner.
 * - Import flow: upload → preview counts + unresolved list + Reconnect list → confirm import →
 *   per-category outcomes, "Re-indexing: N of M documents" progress, and final Reconnect list.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const mockUseWorkspace = vi.fn()
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), back: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => '/settings/move-workspace',
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => mockUseWorkspace(),
}))

const mockApi = vi.hoisted(() => ({
  getMoveCapabilities: vi.fn(),
  startWorkspaceExport: vi.fn(),
  getWorkspaceExportStatus: vi.fn(),
  downloadWorkspaceExport: vi.fn(),
  previewWorkspaceImport: vi.fn(),
  startWorkspaceImport: vi.fn(),
  getWorkspaceImportStatus: vi.fn(),
  moveErrorStatus: (err: unknown) => (err && typeof err === 'object' && 'status' in err ? (err as { status: number }).status : null),
  moveErrorMessage: (err: unknown, fallback: string) => (err instanceof Error ? err.message : fallback),
}))
vi.mock('@/lib/workspace-move/api', () => mockApi)
const mockDownloadBlob = vi.hoisted(() => vi.fn())
vi.mock('@/lib/download-text', () => ({ downloadBlob: mockDownloadBlob }))

import { MoveWorkspaceSection } from '../move-workspace-section'

function renderSection(readOnly = false) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <QueryClientProvider client={client}>
      <MoveWorkspaceSection isOperator readOnly={readOnly} />
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  vi.clearAllMocks()
  window.sessionStorage.clear()
})

afterEach(cleanup)

describe('MoveWorkspaceSection (PRD-273 US-273-08)', () => {
  it('renders nothing and makes zero API calls for non-admin members', () => {
    mockUseWorkspace.mockReturnValue({ workspace: { id: 'ws-1', role: 'member' } })
    const { container } = renderSection()
    expect(container.innerHTML).toBe('')
    expect(mockApi.getMoveCapabilities).not.toHaveBeenCalled()
  })

  it('hides import controls on hosted SaaS (import_enabled=false) while keeping export', async () => {
    mockUseWorkspace.mockReturnValue({ workspace: { id: 'ws-1', role: 'owner' } })
    mockApi.getMoveCapabilities.mockResolvedValue({
      export_enabled: true,
      import_enabled: false,
      storage_configured: true,
      max_upload_mb: 512,
      edition: 'saas',
    })

    renderSection()

    await screen.findByTestId('move-workspace-export-card')
    expect(screen.queryByTestId('move-workspace-import-card')).toBeNull()
    expect(screen.getByTestId('export-personal-data-notice')).toHaveTextContent(/personal data/i)
    expect(screen.getByTestId('export-category-auto')).toBeChecked()
    expect(screen.getByTestId('export-category-auto')).toBeDisabled()
    expect(screen.getByTestId('export-category-board')).not.toBeChecked()
  })

  it('validates short passphrase and starts an export on click', async () => {
    mockUseWorkspace.mockReturnValue({ workspace: { id: 'ws-1', role: 'admin' } })
    mockApi.getMoveCapabilities.mockResolvedValue({
      export_enabled: true,
      import_enabled: true,
      storage_configured: true,
      max_upload_mb: 512,
      edition: 'local',
    })
    mockApi.startWorkspaceExport.mockResolvedValue({
      id: 'exp-1',
      status: 'ready',
      categories: ['auto', 'agents', 'knowledge', 'memory', 'chats', 'deliverables'],
      encrypted: false,
      file_name: 'acme-2026-12-12.automatos-workspace',
      size_bytes: 2048,
      summary: { rows: { agents: 3 }, files: 1 },
      error: null,
      created_at: null,
      started_at: null,
      finished_at: null,
      expires_at: null,
      downloaded_at: null,
      notice: 'Personal data',
    })

    renderSection()
    await screen.findByTestId('move-workspace-export-card')

    // Short passphrase rejected client-side before API call.
    fireEvent.change(screen.getByTestId('export-passphrase-input'), { target: { value: 'too-short' } })
    fireEvent.click(screen.getByTestId('export-start-btn'))
    expect(screen.getByTestId('export-error')).toHaveTextContent(/at least 12 characters/i)
    expect(mockApi.startWorkspaceExport).not.toHaveBeenCalled()

    // Clear passphrase and start export.
    fireEvent.change(screen.getByTestId('export-passphrase-input'), { target: { value: '' } })
    fireEvent.click(screen.getByTestId('export-start-btn'))

    await screen.findByTestId('export-download-btn')
    expect(screen.getByTestId('export-job-status')).toHaveTextContent('acme-2026-12-12.automatos-workspace')
  })

  it('warns that an import may refuse the file, naming the parts over its row limit and the setting', async () => {
    mockUseWorkspace.mockReturnValue({ workspace: { id: 'ws-1', role: 'owner' } })
    mockApi.getMoveCapabilities.mockResolvedValue({
      export_enabled: true, import_enabled: false, storage_configured: true, max_upload_mb: 512, edition: 'saas',
    })
    const job = {
      id: 'exp-big', status: 'ready', categories: ['auto'], encrypted: false, file_name: 'big.automatos-workspace',
      size_bytes: 2048, error: null, created_at: null, started_at: null, finished_at: null, expires_at: null,
      downloaded_at: null, notice: null,
    }
    const over = [{ part: 'sql/messages.jsonl', rows: 300000, limit: 250000 }]
    mockApi.startWorkspaceExport.mockResolvedValueOnce({ ...job, summary: { over_row_limit: over } })

    renderSection()
    fireEvent.click(await screen.findByTestId('export-start-btn'))
    const warning = await screen.findByTestId('export-over-row-limit')
    expect(warning).toHaveTextContent('sql/messages.jsonl (300,000 rows)')
    expect(warning).toHaveTextContent('WORKSPACE_IMPORT_MAX_ROWS_PER_TABLE')

    mockApi.startWorkspaceExport.mockResolvedValueOnce({ ...job, summary: { over_row_limit: [] } })
    fireEvent.click(screen.getByTestId('export-start-btn'))
    await waitFor(() => expect(screen.queryByTestId('export-over-row-limit')).toBeNull())
    expect(screen.getByTestId('export-download-btn')).toBeInTheDocument()
  })

  it('runs upload -> preview (counts, unresolved, reconnect) -> confirm -> progress & re-indexing on local edition', async () => {
    mockUseWorkspace.mockReturnValue({ workspace: { id: 'ws-local', role: 'owner' } })
    mockApi.getMoveCapabilities.mockResolvedValue({
      export_enabled: true,
      import_enabled: true,
      storage_configured: true,
      max_upload_mb: 512,
      edition: 'local',
    })
    mockApi.previewWorkspaceImport.mockResolvedValue({
      format: 'automatos.workspace/v1',
      source: { edition: 'saas', workspace_id: 'ws-cloud', workspace_name: 'Cloud HQ' },
      exported_at: '2026-12-12T09:00:00Z',
      exported_by: 'user:1',
      encrypted: false,
      passphrase_required: false,
      categories: ['auto', 'agents', 'knowledge'],
      counts: { rows: { auto: 1, agents: 4, knowledge: 12 }, files: 3, durable_memory: 8, field_memory: 2 },
      unresolved: [{ kind: 'model', name: 'openai/gpt-5', detail: 'Model is not offered on this install.' }],
      reconnect: { apps: ['github', 'slack'], channels: ['whatsapp'] },
      warnings: {},
    })
    mockApi.startWorkspaceImport.mockResolvedValue({
      id: 'imp-1',
      kind: 'import',
      status: 'ready',
      categories: ['auto', 'agents', 'knowledge'],
      encrypted: false,
      file_name: 'cloud.automatos-workspace',
      size_bytes: 4096,
      summary: {
        categories: {
          auto: { status: 'succeeded', inserted: 0, updated: 1 },
          agents: { status: 'succeeded', inserted: 3, updated: 1 },
          knowledge: { status: 'succeeded', inserted: 12, updated: 0 },
        },
        reindex: { total: 3, completed: 2, failed: 0, status: 'running' },
        reconnect: { apps: ['github', 'slack'], channels: ['whatsapp'] },
      },
      error: null,
      created_at: null,
      started_at: null,
      finished_at: null,
    })

    renderSection()
    await screen.findByTestId('move-workspace-import-card')

    const file = new File(['zipdata'], 'cloud.automatos-workspace', { type: 'application/zip' })
    fireEvent.change(screen.getByTestId('import-file-input'), { target: { files: [file] } })
    fireEvent.click(screen.getByTestId('import-preview-btn'))

    await screen.findByTestId('import-preview')
    expect(screen.getByTestId('import-preview')).toHaveTextContent('Cloud HQ')
    expect(screen.getByTestId('import-unresolved-list')).toHaveTextContent('openai/gpt-5')
    expect(screen.getByTestId('import-preview-reconnect')).toHaveTextContent('github, slack')
    expect(screen.getByTestId('import-preview-reconnect')).toHaveTextContent('whatsapp')

    fireEvent.click(screen.getByTestId('import-confirm-btn'))
    await waitFor(() => expect(screen.getByTestId('import-progress')).toBeInTheDocument())
    expect(screen.getByTestId('import-reindex-progress')).toHaveTextContent('Re-indexing: 2 of 3 documents')
    expect(screen.getByTestId('reconnect-apps')).toHaveTextContent('github, slack')
    expect(screen.getByTestId('reconnect-channels')).toHaveTextContent('whatsapp')
  })

  it('renders nothing when readOnly is true even for an owner', () => {
    mockUseWorkspace.mockReturnValue({ workspace: { id: 'ws-1', role: 'owner' } })
    const { container } = renderSection(true)
    expect(container.innerHTML).toBe('')
    expect(mockApi.getMoveCapabilities).not.toHaveBeenCalled()
  })

  it('downloads export via downloadBlob and marks expired on 410', async () => {
    mockUseWorkspace.mockReturnValue({ workspace: { id: 'ws-1', role: 'owner' } })
    mockApi.getMoveCapabilities.mockResolvedValue({
      export_enabled: true,
      import_enabled: false,
      storage_configured: true,
      max_upload_mb: 512,
      edition: 'saas',
    })
    mockApi.startWorkspaceExport.mockResolvedValue({
      id: 'exp-dl',
      status: 'ready',
      categories: ['auto'],
      encrypted: true,
      file_name: '../evil/acme.automatos-workspace',
      size_bytes: 512,
      summary: {},
      error: null,
      created_at: null,
      started_at: null,
      finished_at: null,
      expires_at: null,
      downloaded_at: null,
      notice: null,
    })
    mockApi.downloadWorkspaceExport.mockRejectedValueOnce(Object.assign(new Error('Gone'), { status: 410 }))

    renderSection()
    await screen.findByTestId('move-workspace-export-card')
    fireEvent.click(screen.getByTestId('export-start-btn'))
    await screen.findByTestId('export-download-btn')

    fireEvent.click(screen.getByTestId('export-download-btn'))
    await waitFor(() =>
      expect(screen.getByTestId('export-job-status')).toHaveTextContent(/download link has expired/i),
    )

    // Fresh ready export succeeds and passes sanitized filename to downloadBlob.
    mockApi.downloadWorkspaceExport.mockResolvedValueOnce(new Blob(['zip']))
    fireEvent.click(screen.getByTestId('export-start-btn'))
    await screen.findByTestId('export-download-btn')
    fireEvent.click(screen.getByTestId('export-download-btn'))
    await waitFor(() =>
      expect(screen.getByTestId('export-job-status')).toHaveTextContent(/deleted from the server/i),
    )
    expect(mockDownloadBlob).toHaveBeenCalledWith('..evilacme.automatos-workspace', expect.any(Blob))
  })

  it('handles encrypted unlock flow, preserves unticked categories, and shows unresolved + dropped references', async () => {
    mockUseWorkspace.mockReturnValue({ workspace: { id: 'ws-local', role: 'owner' } })
    mockApi.getMoveCapabilities.mockResolvedValue({
      export_enabled: true,
      import_enabled: true,
      storage_configured: true,
      max_upload_mb: 1,
      edition: 'local',
    })
    mockApi.previewWorkspaceImport
      .mockResolvedValueOnce({
        format: 'automatos.workspace/v1',
        source: { edition: 'saas', workspace_id: 'ws-enc', workspace_name: 'Encrypted Co' },
        exported_at: '2026-12-12T09:00:00Z',
        exported_by: 'user:1',
        encrypted: true,
        passphrase_required: true,
        categories: ['auto', 'agents', 'knowledge'],
        counts: { rows: { auto: 1, agents: 2, knowledge: 5 }, files: 1, durable_memory: 0, field_memory: 0 },
        unresolved: [],
        reconnect: { apps: [], channels: [] },
        warnings: {},
      })
      .mockResolvedValueOnce({
        format: 'automatos.workspace/v1',
        source: { edition: 'saas', workspace_id: 'ws-enc', workspace_name: 'Encrypted Co' },
        exported_at: '2026-12-12T09:00:00Z',
        exported_by: 'user:1',
        encrypted: true,
        passphrase_required: false,
        categories: ['auto', 'agents', 'knowledge'],
        counts: { rows: { auto: 1, agents: 2, knowledge: 5 }, files: 1, durable_memory: 0, field_memory: 0 },
        unresolved: [],
        reconnect: { apps: [], channels: [] },
        warnings: {},
      })
    mockApi.startWorkspaceImport.mockResolvedValue({
      id: 'imp-enc',
      kind: 'import',
      status: 'ready',
      categories: ['auto', 'agents'],
      encrypted: true,
      file_name: 'enc.automatos-workspace',
      size_bytes: 128,
      summary: {
        categories: { auto: { status: 'succeeded' }, agents: { status: 'succeeded' } },
        unresolved: [{ kind: 'model', name: 'anthropic/claude-9', detail: 'Not available' }],
        dropped_references: [{ table: 'tasks', column: 'agent_id', source_id: 'a-1', reason: 'category excluded' }],
        reconnect: { apps: [], channels: [] },
      },
      error: null,
      created_at: null,
      started_at: null,
      finished_at: null,
    })

    renderSection()
    await screen.findByTestId('move-workspace-import-card')

    // Reject oversized file before calling preview API.
    const bigFile = new File([new Uint8Array(2 * 1024 * 1024)], 'huge.automatos-workspace')
    fireEvent.change(screen.getByTestId('import-file-input'), { target: { files: [bigFile] } })
    fireEvent.click(screen.getByTestId('import-preview-btn'))
    expect(screen.getByTestId('import-error')).toHaveTextContent(/upload limit \(1 MB\)/i)
    expect(mockApi.previewWorkspaceImport).not.toHaveBeenCalled()

    // Select normal encrypted archive and preview.
    const encFile = new File(['enc'], 'enc.automatos-workspace')
    fireEvent.change(screen.getByTestId('import-file-input'), { target: { files: [encFile] } })
    fireEvent.click(screen.getByTestId('import-preview-btn'))
    await screen.findByTestId('import-unlock-btn')

    // Untick knowledge before unlocking.
    fireEvent.click(screen.getByTestId('import-category-knowledge'))
    expect(screen.getByTestId('import-category-knowledge')).not.toBeChecked()

    // Clicking Unlock with empty passphrase is blocked client-side.
    fireEvent.click(screen.getByTestId('import-unlock-btn'))
    expect(screen.getByTestId('import-error')).toHaveTextContent(/enter the archive passphrase/i)
    expect(mockApi.previewWorkspaceImport).toHaveBeenCalledTimes(1)

    // Enter passphrase and unlock — knowledge stays unticked!
    fireEvent.change(screen.getByTestId('import-passphrase-input'), { target: { value: 'correct horse battery staple' } })
    fireEvent.click(screen.getByTestId('import-unlock-btn'))
    await screen.findByTestId('import-confirm-btn')
    expect(screen.getByTestId('import-category-knowledge')).not.toBeChecked()

    fireEvent.click(screen.getByTestId('import-confirm-btn'))
    await screen.findByTestId('import-progress')
    expect(mockApi.startWorkspaceImport).toHaveBeenCalledWith(
      encFile,
      ['auto', 'agents'],
      'correct horse battery staple',
    )
    expect(screen.getByTestId('import-progress-unresolved')).toHaveTextContent('anthropic/claude-9')
    expect(screen.getByTestId('import-dropped-refs')).toHaveTextContent('Dropped 1 unmapped reference')
  })

  it('extracts FastAPI string and 422 validation array error details via moveErrorMessage', async () => {
    const actual = await vi.importActual<typeof import('@/lib/workspace-move/api')>('@/lib/workspace-move/api')
    expect(actual.moveErrorMessage({ body: { detail: 'Wrong passphrase' } }, 'fallback')).toBe('Wrong passphrase')
    expect(
      actual.moveErrorMessage(
        { body: { detail: [{ loc: ['body', 'passphrase'], msg: 'too short' }] } },
        'fallback',
      ),
    ).toBe('too short')
    expect(actual.moveErrorMessage({ body: { detail: { message: 'Archive expired' } } }, 'fallback')).toBe(
      'Archive expired',
    )
    expect(actual.moveErrorMessage(new Error('network boom'), 'fallback')).toBe('network boom')
    expect(actual.moveErrorMessage(null, 'fallback')).toBe('fallback')
  })

  it('restores a pending/ready export job across remounts via sessionStorage and clears passphrase on preview error', async () => {
    mockUseWorkspace.mockReturnValue({ workspace: { id: 'ws-persist', role: 'owner' } })
    mockApi.getMoveCapabilities.mockResolvedValue({
      export_enabled: true,
      import_enabled: true,
      storage_configured: true,
      max_upload_mb: 512,
      edition: 'local',
    })
    window.sessionStorage.setItem('automatos:workspace-move:export:ws-persist', 'exp-restored')
    mockApi.getWorkspaceExportStatus.mockResolvedValueOnce({
      id: 'exp-restored',
      status: 'ready',
      categories: ['auto'],
      encrypted: false,
      file_name: 'restored.automatos-workspace',
      size_bytes: 1024,
      summary: {},
      error: null,
      created_at: null,
      started_at: null,
      finished_at: null,
      expires_at: null,
      downloaded_at: null,
      notice: null,
    })
    mockApi.previewWorkspaceImport.mockRejectedValueOnce(new Error('Wrong passphrase'))

    renderSection()
    await screen.findByTestId('export-download-btn')
    expect(screen.getByTestId('export-job-status')).toHaveAttribute('role', 'status')
    expect(screen.getByTestId('export-job-status')).toHaveTextContent('restored.automatos-workspace')

    // Failed preview clears the passphrase input so stale/wrong secrets don't stay in state.
    const file = new File(['enc'], 'enc.automatos-workspace')
    fireEvent.change(screen.getByTestId('import-file-input'), { target: { files: [file] } })
    fireEvent.change(screen.getByTestId('import-passphrase-input'), { target: { value: 'wrong-passphrase' } })
    fireEvent.click(screen.getByTestId('import-preview-btn'))
    await screen.findByTestId('import-error')
    expect(screen.getByTestId('import-passphrase-input')).toHaveValue('')
  })
})
