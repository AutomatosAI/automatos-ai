/**
 * PRD-273 US-273-08 — typed client for `/api/workspace-move/*`.
 *
 * Every call goes through `apiClient.request` / `apiClient.requestBlob` so auth headers,
 * `X-Workspace-ID`, session cookies, and `ApiHttpError` handling stay in one place (AGENTS.md).
 */
import { apiClient } from '@/lib/api-client'

export type MoveCategoryId =
  | 'auto'
  | 'agents'
  | 'knowledge'
  | 'memory'
  | 'chats'
  | 'deliverables'
  | 'board'

export interface WorkspaceMoveCapabilities {
  readonly export_enabled: boolean
  readonly import_enabled: boolean
  readonly storage_configured: boolean
  readonly max_upload_mb: number
  readonly edition: string
}

/** A part of an export file (`sql/documents.jsonl`), its rows, and the most an import takes for one part. */
export interface OverRowLimit {
  readonly part: string
  readonly rows: number
  readonly limit: number
}

export interface WorkspaceExportJob {
  readonly id: string
  readonly status: 'queued' | 'running' | 'ready' | 'downloaded' | 'expired' | 'failed'
  readonly categories: readonly string[]
  readonly encrypted: boolean
  readonly file_name: string | null
  readonly size_bytes: number | null
  readonly summary: {
    readonly rows?: Readonly<Record<string, number>>
    readonly files?: number
    readonly skipped_tables?: number
    readonly skipped_files?: number
    readonly unbundled?: number
    /** The parts with more rows than an import takes with the exporting install's setting. */
    readonly over_row_limit?: readonly OverRowLimit[]
  }
  readonly error: string | null
  readonly created_at: string | null
  readonly started_at: string | null
  readonly finished_at: string | null
  readonly expires_at: string | null
  readonly downloaded_at: string | null
  readonly notice: string
}

export interface UnresolvedItem {
  readonly kind: string
  readonly name: string
  readonly detail?: string
}

export interface ReconnectList {
  readonly apps: readonly string[]
  readonly channels: readonly string[]
}

export interface WorkspaceImportPreview {
  readonly format: string
  readonly source: {
    readonly edition?: string
    readonly alembic_head?: string | null
    readonly workspace_id: string
    readonly workspace_name: string
  }
  readonly exported_at: string | null
  readonly exported_by: string | null
  readonly encrypted: boolean
  readonly passphrase_required: boolean
  readonly categories: readonly MoveCategoryId[]
  readonly counts: {
    readonly rows: Readonly<Record<string, number>>
    readonly files: number
    readonly durable_memory: number
    readonly field_memory: number
  }
  readonly unresolved: readonly UnresolvedItem[]
  readonly reconnect: ReconnectList
  readonly warnings: {
    readonly skipped_tables?: readonly unknown[]
    readonly skipped_files?: readonly unknown[]
    readonly unbundled?: readonly unknown[]
  }
}

export interface CategoryOutcome {
  readonly status: 'succeeded' | 'failed' | string
  readonly inserted?: number
  readonly updated?: number
  readonly skipped?: number
  readonly error?: string
}

export interface ReindexProgress {
  readonly total: number
  readonly completed: number
  readonly failed: number
  readonly status: 'queued' | 'running' | 'done' | string
}

export interface DroppedReference {
  readonly table: string
  readonly column: string
  readonly target: string
  readonly source_id: string
}

export interface WorkspaceImportJob {
  readonly id: string
  readonly kind: 'import'
  readonly status: 'queued' | 'running' | 'ready' | 'failed'
  readonly categories: readonly string[]
  readonly encrypted: boolean
  readonly file_name: string | null
  readonly size_bytes: number | null
  readonly summary: {
    readonly source?: { readonly workspace_name?: string; readonly workspace_id?: string }
    readonly categories?: Readonly<Record<string, CategoryOutcome>>
    readonly files?: { readonly documents?: number; readonly deliverables?: number; readonly skipped?: number }
    readonly reindex?: ReindexProgress
    readonly unresolved?: readonly UnresolvedItem[]
    readonly dropped_references?: readonly DroppedReference[]
    readonly reconnect?: ReconnectList
  }
  readonly error: string | null
  readonly created_at: string | null
  readonly started_at: string | null
  readonly finished_at: string | null
}

export function getMoveCapabilities(): Promise<WorkspaceMoveCapabilities> {
  return apiClient.request<WorkspaceMoveCapabilities>('/api/workspace-move/capabilities')
}

export function startWorkspaceExport(
  categories: readonly MoveCategoryId[],
  passphrase?: string,
): Promise<WorkspaceExportJob> {
  const payload: Record<string, unknown> = { categories: [...categories] }
  if (passphrase && passphrase.length > 0) {
    payload.passphrase = passphrase
  }
  return apiClient.request<WorkspaceExportJob>('/api/workspace-move/export', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function getWorkspaceExportStatus(jobId: string): Promise<WorkspaceExportJob> {
  return apiClient.request<WorkspaceExportJob>(`/api/workspace-move/export/${encodeURIComponent(jobId)}`)
}

export function downloadWorkspaceExport(jobId: string): Promise<Blob> {
  return apiClient.requestBlob(`/api/workspace-move/export/${encodeURIComponent(jobId)}/file`)
}

export function previewWorkspaceImport(file: File, passphrase?: string): Promise<WorkspaceImportPreview> {
  const form = new FormData()
  form.append('file', file)
  if (passphrase) {
    form.append('passphrase', passphrase)
  }
  return apiClient.request<WorkspaceImportPreview>('/api/workspace-move/import/preview', {
    method: 'POST',
    body: form,
  })
}

export function startWorkspaceImport(
  file: File,
  categories: readonly MoveCategoryId[],
  passphrase?: string,
): Promise<WorkspaceImportJob> {
  const form = new FormData()
  form.append('file', file)
  form.append('categories', JSON.stringify([...categories]))
  if (passphrase) {
    form.append('passphrase', passphrase)
  }
  return apiClient.request<WorkspaceImportJob>('/api/workspace-move/import', {
    method: 'POST',
    body: form,
  })
}

export function getWorkspaceImportStatus(jobId: string): Promise<WorkspaceImportJob> {
  return apiClient.request<WorkspaceImportJob>(`/api/workspace-move/import/${encodeURIComponent(jobId)}`)
}

/** Return the HTTP status code on an `ApiHttpError`-shaped error, or null. */
export function moveErrorStatus(err: unknown): number | null {
  if (err && typeof err === 'object' && 'status' in err) {
    const status = (err as { status?: unknown }).status
    return typeof status === 'number' ? status : null
  }
  return null
}

/** Extract a clean user-facing error message from an `ApiHttpError` or generic error. */
export function moveErrorMessage(err: unknown, fallback: string): string {
  if (err && typeof err === 'object' && 'body' in err) {
    const body = (err as { body?: { detail?: unknown } }).body
    const detail = body?.detail
    if (typeof detail === 'string' && detail.trim()) return detail
    if (Array.isArray(detail)) {
      const msgs = detail
        .map((item) => (item && typeof item === 'object' && 'msg' in item ? String((item as { msg?: unknown }).msg ?? '') : ''))
        .filter(Boolean)
      if (msgs.length > 0) return msgs.join('; ')
    }
    if (detail && typeof detail === 'object' && 'message' in detail) {
      const msg = (detail as { message?: unknown }).message
      if (typeof msg === 'string' && msg.trim()) return msg
    }
  }
  if (err instanceof Error && err.message) return err.message
  return fallback
}
