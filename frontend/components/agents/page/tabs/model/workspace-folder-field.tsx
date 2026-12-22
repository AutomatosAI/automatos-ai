'use client'

/**
 * PRD-239 — a session agent's workspace folder, with what the host says of it, its "own git worktree per
 * ticket" choice and its permission mode. Moved from the Runtime section. Each edit goes to the page's
 * settings form (`setRuntimeField`); Save sends it. A viewer reads the three as text, and still reads the
 * host's verdict on the folder. The card it is in asks the host (`folder-card.tsx`).
 */
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { PermissionModeSelect, permissionModeLabel } from '@/components/settings/PermissionModePicker'
import { describeWorkspaceCheck, type RuntimeFields, type WorkspaceVerdict } from '@/components/agents/runtime-section'
import {
  FOLDER_CHECK_FAILED, FOLDER_CHECKING, FOLDER_DEFAULT, FOLDER_HINT, FOLDER_LABEL, FOLDER_PLACEHOLDER, OFF, ON,
  OPEN_IN_CANVAS, PERMISSION_MODE_DEFAULT, PERMISSION_MODE_LABEL, WORKTREE_HINT, WORKTREE_LABEL,
} from './model-copy'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { ReadOnlyValue } from '@/components/shared/page/page-parts'
import type { SetRuntimeField } from './model-tab-model'
import type { WorkspaceCheckRead } from './use-session-reads'

export const VERDICT_CLASS: Record<WorkspaceVerdict['tone'], string> = {
  ok: 'text-[hsl(var(--success))]',
  warn: 'text-[hsl(var(--warning))]',
  error: 'text-[hsl(var(--destructive))]',
}

/** What this folder means: valid, allowed by the host, browsable in the Canvas. */
function FolderVerdict({ path, read }: { path: string; read: WorkspaceCheckRead }) {
  const { check, failed } = read
  if (!path.trim()) return null
  const verdict = check ? describeWorkspaceCheck(check) : null
  if (!verdict) {
    return (
      <p className="text-xs text-muted-foreground" data-testid="workspace-check">
        {failed ? FOLDER_CHECK_FAILED : FOLDER_CHECKING}
      </p>
    )
  }
  return (
    <p className="text-xs" data-testid="workspace-check">
      <span className={VERDICT_CLASS[verdict.tone]}>
        {verdict.text}
        {verdict.canvasRoot && (
          <>
            {' '}
            <a
              href={`/chat?repo=${encodeURIComponent(verdict.canvasRoot)}`}
              className="underline underline-offset-2"
              data-testid="workspace-open-canvas"
            >
              {OPEN_IN_CANVAS}
            </a>
          </>
        )}
      </span>
    </p>
  )
}

interface WorkspaceFolderFieldProps {
  readonly value: RuntimeFields
  readonly onChange: SetRuntimeField
  readonly canEdit: boolean
  /** What the host says of the folder typed. */
  readonly read: WorkspaceCheckRead
}

function WorkspaceFolderReadOnly({ value, read }: Pick<WorkspaceFolderFieldProps, 'value' | 'read'>) {
  const mode = value.cli_permission_mode ? permissionModeLabel(value.cli_permission_mode) : PERMISSION_MODE_DEFAULT
  return (
    <div className="space-y-3">
      <ReadOnlyValue label={FOLDER_LABEL} value={value.cli_working_directory.trim() || FOLDER_DEFAULT} />
      <FolderVerdict path={value.cli_working_directory} read={read} />
      <ReadOnlyValue label={WORKTREE_LABEL} value={value.cli_worktree ? ON : OFF} testId="cli-worktree-read-only" />
      <ReadOnlyValue label={PERMISSION_MODE_LABEL} value={mode} />
    </div>
  )
}

export function WorkspaceFolderField({ value, onChange, canEdit, read }: WorkspaceFolderFieldProps) {
  if (!canEdit) return <WorkspaceFolderReadOnly value={value} read={read} />
  return (
    <div className="space-y-1">
      <Label htmlFor="cli-working-directory" className="text-xs">{FOLDER_LABEL}</Label>
      <Input
        id="cli-working-directory"
        placeholder={FOLDER_PLACEHOLDER}
        value={value.cli_working_directory}
        onChange={(e) => onChange('cli_working_directory', e.target.value)}
      />
      <p className={`text-xs text-muted-foreground ${READABLE_CLASS}`}>{FOLDER_HINT}</p>
      <label className={`flex items-start gap-2 text-xs text-muted-foreground ${READABLE_CLASS}`} data-testid="cli-worktree">
        <input
          type="checkbox"
          className="mt-0.5"
          checked={value.cli_worktree}
          onChange={(e) => onChange('cli_worktree', e.target.checked)}
        />
        <span>
          <span className="font-medium text-foreground">{WORKTREE_LABEL}</span>. {WORKTREE_HINT}
        </span>
      </label>
      <PermissionModeSelect value={value.cli_permission_mode} onChange={(mode) => onChange('cli_permission_mode', mode)} />
      <FolderVerdict path={value.cli_working_directory} read={read} />
    </div>
  )
}
