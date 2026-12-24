'use client'

/**
 * PRD-273 US-273-08 — Export workspace card: category checkboxes, optional passphrase,
 * sequential job polling, and single-use download via shared `downloadBlob`.
 */
import { AlertTriangle, Download, Loader2, Lock } from 'lucide-react'
import { useState } from 'react'

import { SettingsCard } from '@/components/shared/fold/settings-card'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { downloadBlob } from '@/lib/download-text'
import {
  downloadWorkspaceExport,
  getWorkspaceExportStatus,
  moveErrorMessage,
  moveErrorStatus,
  startWorkspaceExport,
} from '@/lib/workspace-move/api'
import type { MoveCategoryId, WorkspaceExportJob } from '@/lib/workspace-move/api'
import {
  DEFAULT_EXPORT_CATEGORIES,
  MIN_PASSPHRASE_LENGTH,
  MOVE_CATEGORIES,
  NO_STORAGE_NOTICE,
  PERSONAL_DATA_NOTICE,
  formatBytes,
  overRowLimitNotice,
} from './copy'
import { moveJobStorageKey, useMoveJobPoll, useRestoreMoveJob, writeStoredJobId } from './use-move-poll'

const MAX_PASSPHRASE_LENGTH = 1024
const FALLBACK_FILENAME = 'workspace.automatos-workspace'
const REFRESH_FAILED = 'Could not refresh export status.'

interface ExportCardProps {
  readonly workspaceId: string
  readonly storageConfigured: boolean
}

function sanitizeFileName(raw: string | null | undefined): string {
  const cleaned = (raw ?? '').replace(/[/\\\x00-\x1f\x7f]/g, '').trim()
  return cleaned || FALLBACK_FILENAME
}

function CategoryCheckboxes({
  selected,
  disabled,
  onToggle,
}: {
  readonly selected: ReadonlySet<MoveCategoryId>
  readonly disabled: boolean
  readonly onToggle: (id: MoveCategoryId) => void
}) {
  return (
    <div className="flex flex-col gap-2 py-2" data-testid="export-categories">
      {MOVE_CATEGORIES.map((cat) => (
        <label key={cat.id} className="flex items-start gap-2.5 text-[13px] cursor-pointer">
          <input
            type="checkbox"
            checked={selected.has(cat.id)}
            disabled={disabled || Boolean(cat.locked)}
            onChange={() => onToggle(cat.id)}
            data-testid={`export-category-${cat.id}`}
            className="mt-0.5"
          />
          <span>
            <span className="font-medium text-foreground">{cat.label}</span>
            {cat.locked && <span className="ml-1.5 text-xs text-muted-foreground">(always included)</span>}
            <span className="block text-xs text-muted-foreground">{cat.description}</span>
          </span>
        </label>
      ))}
    </div>
  )
}

function ExportJobBanner({
  job,
  downloading,
  onDownload,
}: {
  readonly job: WorkspaceExportJob
  readonly downloading: boolean
  readonly onDownload: () => void
}) {
  const active = job.status === 'queued' || job.status === 'running'
  const overLimit = job.summary?.over_row_limit ?? []
  return (
    <div
      className="mt-3 rounded-md border border-border bg-muted/30 p-3 text-[13px]"
      role="status"
      aria-live="polite"
      data-testid="export-job-status"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="font-medium text-foreground">
          {active && 'Exporting workspace…'}
          {job.status === 'ready' && `Ready: ${job.file_name ?? FALLBACK_FILENAME}`}
          {job.status === 'downloaded' && 'Downloaded — this single-use file has been deleted from the server.'}
          {job.status === 'expired' && 'This download link has expired. Start a new export.'}
          {job.status === 'failed' && (job.error ?? 'Export failed.')}
        </span>
        {job.size_bytes != null && job.status === 'ready' && (
          <span className="text-xs text-muted-foreground">{formatBytes(job.size_bytes)}</span>
        )}
      </div>
      {overLimit.length > 0 && (
        <Alert variant="warning" size="compact" role="note" className="mt-2.5" data-testid="export-over-row-limit">
          <AlertTriangle />
          <AlertDescription className="break-words text-xs">{overRowLimitNotice(overLimit)}</AlertDescription>
        </Alert>
      )}
      {job.status === 'ready' && (
        <div className="mt-2.5 flex items-center gap-3">
          <Button type="button" size="sm" disabled={downloading} onClick={onDownload} data-testid="export-download-btn">
            {downloading ? <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" /> : <Download className="mr-1.5 h-3.5 w-3.5" />}
            Download file (single-use)
          </Button>
          {job.encrypted && (
            <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
              <Lock className="h-3 w-3" /> Encrypted with passphrase
            </span>
          )}
        </div>
      )}
    </div>
  )
}

function isKeepableExport(job: WorkspaceExportJob): boolean {
  return job.status === 'queued' || job.status === 'running' || job.status === 'ready'
}

export function ExportCard({ workspaceId, storageConfigured }: ExportCardProps) {
  const [selected, setSelected] = useState<Set<MoveCategoryId>>(() => new Set(DEFAULT_EXPORT_CATEGORIES))
  const [passphrase, setPassphrase] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [downloading, setDownloading] = useState(false)
  const [job, setJob] = useState<WorkspaceExportJob | null>(null)
  const [error, setError] = useState<string | null>(null)

  const storageKey = moveJobStorageKey('export', workspaceId)
  const jobActive = job?.status === 'queued' || job?.status === 'running'

  useRestoreMoveJob(
    storageKey,
    getWorkspaceExportStatus,
    isKeepableExport,
    (restored) => {
      setError(null)
      setJob(restored)
    },
    (err) => setError(moveErrorMessage(err, REFRESH_FAILED)),
  )

  useMoveJobPoll(
    job?.id ?? null,
    Boolean(jobActive),
    getWorkspaceExportStatus,
    (updated) => {
      setError(null)
      setJob(updated)
      if (!isKeepableExport(updated)) writeStoredJobId(storageKey, null)
    },
    (err, stopped) => {
      const msg = moveErrorMessage(err, REFRESH_FAILED)
      setError(msg)
      if (stopped) {
        writeStoredJobId(storageKey, null)
        setJob((prev) => (prev ? { ...prev, status: 'failed', error: msg } : prev))
      }
    },
  )

  function toggleCategory(id: MoveCategoryId) {
    if (id === 'auto') return
    setSelected((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  async function handleStartExport() {
    setError(null)
    if (passphrase.length > 0 && passphrase.length < MIN_PASSPHRASE_LENGTH) {
      setError(`Passphrase must be at least ${MIN_PASSPHRASE_LENGTH} characters, or leave blank.`)
      return
    }
    setSubmitting(true)
    try {
      const created = await startWorkspaceExport([...selected], passphrase || undefined)
      setJob(created)
      writeStoredJobId(storageKey, isKeepableExport(created) ? created.id : null)
      setPassphrase('')
    } catch (err) {
      setError(moveErrorMessage(err, 'Could not start workspace export.'))
    } finally {
      setSubmitting(false)
    }
  }

  async function handleDownload() {
    if (!job) return
    setDownloading(true)
    setError(null)
    try {
      const blob = await downloadWorkspaceExport(job.id)
      downloadBlob(sanitizeFileName(job.file_name), blob)
      writeStoredJobId(storageKey, null)
      setJob({ ...job, status: 'downloaded' })
    } catch (err) {
      if (moveErrorStatus(err) === 410) {
        writeStoredJobId(storageKey, null)
        setJob({ ...job, status: 'expired' })
      }
      setError(moveErrorMessage(err, 'Could not download export file.'))
    } finally {
      setDownloading(false)
    }
  }

  return (
    <SettingsCard
      alwaysOpen
      title="Export workspace"
      description="Bundle this workspace into one .automatos-workspace file to move it to another install."
      testId="move-workspace-export-card"
    >
      <div className="py-3">
        <p className="mb-3 text-xs text-muted-foreground" data-testid="export-personal-data-notice">
          {PERSONAL_DATA_NOTICE}
        </p>
        {!storageConfigured && (
          <p className="mb-3 rounded-md border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-foreground">
            {NO_STORAGE_NOTICE}
          </p>
        )}
        <CategoryCheckboxes selected={selected} disabled={submitting || Boolean(jobActive)} onToggle={toggleCategory} />
        <div className="mt-3 max-w-md">
          <label htmlFor="move-export-passphrase" className="block text-xs font-medium text-foreground">
            Optional passphrase (min {MIN_PASSPHRASE_LENGTH} characters)
          </label>
          <Input
            id="move-export-passphrase"
            type="password"
            autoComplete="new-password"
            maxLength={MAX_PASSPHRASE_LENGTH}
            value={passphrase}
            onChange={(e) => setPassphrase(e.target.value)}
            placeholder="Leave blank for an unencrypted archive"
            disabled={submitting || Boolean(jobActive)}
            className="mt-1"
            data-testid="export-passphrase-input"
          />
        </div>
        {error && (
          <p className="mt-2 text-xs text-destructive" role="alert" data-testid="export-error">
            {error}
          </p>
        )}
        <div className="mt-4">
          <Button
            type="button"
            disabled={!storageConfigured || submitting || Boolean(jobActive)}
            onClick={handleStartExport}
            data-testid="export-start-btn"
          >
            {(submitting || jobActive) && <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />}
            Export workspace
          </Button>
          <p className="mt-2 text-xs text-muted-foreground">
            For very large self-hosted workspaces, run <code>python -m scripts.workspace_move export &lt;file&gt;</code> on the server.
          </p>
        </div>
        {job && <ExportJobBanner job={job} downloading={downloading} onDownload={handleDownload} />}
      </div>
    </SettingsCard>
  )
}
