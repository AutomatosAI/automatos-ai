'use client'

/**
 * PRD-273 US-273-08 — Import workspace card (self-hosted editions only):
 * upload `.automatos-workspace`, preview counts & unresolved items, confirm import,
 * poll per-category & re-indexing progress, and display the Reconnect list.
 */
import { Loader2, Upload } from 'lucide-react'
import { useRef, useState } from 'react'

import { SettingsCard } from '@/components/shared/fold/settings-card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
  getWorkspaceImportStatus,
  moveErrorMessage,
  previewWorkspaceImport,
  startWorkspaceImport,
} from '@/lib/workspace-move/api'
import type { MoveCategoryId, WorkspaceImportJob, WorkspaceImportPreview } from '@/lib/workspace-move/api'
import { ImportPreviewPanel } from './import-preview-panel'
import { ImportProgressPanel } from './import-progress-panel'
import { moveJobStorageKey, useMoveJobPoll, useRestoreMoveJob, writeStoredJobId } from './use-move-poll'

const MAX_PASSPHRASE_LENGTH = 1024
const BYTES_PER_MB = 1024 * 1024
const REFRESH_FAILED = 'Could not refresh import status.'

interface ImportCardProps {
  readonly workspaceId: string
  readonly maxUploadMb: number
}

function ImportFileForm({
  file,
  passphrase,
  busy,
  previewing,
  onFileChange,
  onPassphraseChange,
  onPreview,
}: {
  readonly file: File | null
  readonly passphrase: string
  readonly busy: boolean
  readonly previewing: boolean
  readonly onFileChange: (f: File | null) => void
  readonly onPassphraseChange: (val: string) => void
  readonly onPreview: () => void
}) {
  return (
    <div className="flex max-w-md flex-col gap-3">
      <div>
        <label htmlFor="move-import-file" className="block text-xs font-medium text-foreground">
          Workspace file (.automatos-workspace)
        </label>
        <Input
          id="move-import-file" type="file" accept=".automatos-workspace,.zip" disabled={busy}
          onChange={(e) => onFileChange(e.target.files?.[0] ?? null)}
          className="mt-1" data-testid="import-file-input"
        />
      </div>
      <div>
        <label htmlFor="move-import-passphrase" className="block text-xs font-medium text-foreground">
          Passphrase (only if the file is encrypted)
        </label>
        <Input
          id="move-import-passphrase" type="password" autoComplete="new-password"
          maxLength={MAX_PASSPHRASE_LENGTH} value={passphrase}
          onChange={(e) => onPassphraseChange(e.target.value)} placeholder="Leave blank if unencrypted"
          disabled={busy} className="mt-1" data-testid="import-passphrase-input"
        />
      </div>
      <div>
        <Button type="button" variant="outline" disabled={!file || busy} onClick={onPreview} data-testid="import-preview-btn">
          {previewing ? <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" /> : <Upload className="mr-1.5 h-3.5 w-3.5" />}
          Preview import
        </Button>
      </div>
    </div>
  )
}

function isActiveImport(job: WorkspaceImportJob): boolean {
  return job.status === 'queued' || job.status === 'running'
}

export function ImportCard({ workspaceId, maxUploadMb }: ImportCardProps) {
  const [file, setFile] = useState<File | null>(null)
  const [passphrase, setPassphrase] = useState('')
  const [previewing, setPreviewing] = useState(false)
  const [preview, setPreview] = useState<WorkspaceImportPreview | null>(null)
  const [selectedCategories, setSelectedCategories] = useState<Set<MoveCategoryId>>(() => new Set(['auto']))
  const [starting, setStarting] = useState(false)
  const [job, setJob] = useState<WorkspaceImportJob | null>(null)
  const [error, setError] = useState<string | null>(null)
  const reqSeq = useRef(0)

  const storageKey = moveJobStorageKey('import', workspaceId)
  const jobActive = Boolean(job && isActiveImport(job))
  const busy = previewing || starting || jobActive

  useRestoreMoveJob(
    storageKey,
    getWorkspaceImportStatus,
    isActiveImport,
    (restored) => {
      setError(null)
      setJob(restored)
    },
    (err) => setError(moveErrorMessage(err, REFRESH_FAILED)),
  )

  useMoveJobPoll(
    job?.id ?? null,
    jobActive,
    getWorkspaceImportStatus,
    (updated) => {
      setError(null)
      setJob(updated)
      if (!isActiveImport(updated)) writeStoredJobId(storageKey, null)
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

  function handleFileChange(nextFile: File | null) {
    reqSeq.current += 1
    setFile(nextFile)
    setPassphrase('')
    setPreview(null)
    setJob(null)
    setError(null)
  }

  async function runPreview(requirePassphrase = false) {
    if (!file) return
    if (file.size > maxUploadMb * BYTES_PER_MB) {
      setError(`File exceeds the browser upload limit (${maxUploadMb} MB). Use the server CLI command instead.`)
      return
    }
    if (requirePassphrase && !passphrase.trim()) {
      setError('Enter the archive passphrase before unlocking.')
      return
    }
    const id = ++reqSeq.current
    setError(null)
    setPreviewing(true)
    try {
      const result = await previewWorkspaceImport(file, passphrase || undefined)
      if (id !== reqSeq.current) return
      const keepExistingSelection = Boolean(preview?.passphrase_required && !result.passphrase_required)
      setPreview(result)
      if (!keepExistingSelection) {
        setSelectedCategories(new Set(result.categories))
      }
    } catch (err) {
      if (id === reqSeq.current) {
        setPassphrase('')
        setError(moveErrorMessage(err, 'Could not validate workspace archive.'))
      }
    } finally {
      if (id === reqSeq.current) setPreviewing(false)
    }
  }

  function toggleCategory(id: MoveCategoryId) {
    if (id === 'auto') return
    setSelectedCategories((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  async function handleConfirmImport() {
    if (!file) return
    setError(null)
    setStarting(true)
    try {
      const created = await startWorkspaceImport(file, [...selectedCategories], passphrase || undefined)
      setJob(created)
      writeStoredJobId(storageKey, isActiveImport(created) ? created.id : null)
      setPassphrase('')
    } catch (err) {
      setPassphrase('')
      setError(moveErrorMessage(err, 'Could not start workspace import.'))
    } finally {
      setStarting(false)
    }
  }

  return (
    <SettingsCard
      alwaysOpen
      title="Import workspace"
      description="Upload a .automatos-workspace file to bring Auto, memories, documents, agents, and chats onto this install."
      testId="move-workspace-import-card"
    >
      <div className="py-3">
        <p className="mb-3 text-xs text-muted-foreground">
          Browser uploads support files up to {maxUploadMb} MB. For larger archives, run{' '}
          <code>python -m scripts.workspace_move import &lt;file&gt;</code> inside the backend container.
        </p>

        <ImportFileForm
          file={file} passphrase={passphrase} busy={busy} previewing={previewing}
          onFileChange={handleFileChange} onPassphraseChange={setPassphrase}
          onPreview={() => runPreview(false)}
        />

        {error && (
          <p className="mt-2.5 text-xs text-destructive" role="alert" data-testid="import-error">
            {error}
          </p>
        )}
        {preview && !job && (
          <ImportPreviewPanel
            preview={preview} selectedCategories={selectedCategories}
            previewing={previewing} importing={starting}
            onToggleCategory={toggleCategory} onConfirmImport={handleConfirmImport}
            onUnlock={() => runPreview(true)}
          />
        )}
        {job && <ImportProgressPanel job={job} />}
      </div>
    </SettingsCard>
  )
}
