'use client'

/**
 * PRD-315 6.5 — a session agent's workspace folder in a card that opens and closes. Closed, it says the folder,
 * whether each ticket gets its own git worktree, and the permission mode when one is chosen; and what the host
 * says of the folder when that is a warning or a refusal, so a folder a session cannot run in is never hidden.
 * The host is asked once, here, for the line and for the field (`workspace-folder-field.tsx`).
 */
import { permissionModeLabel } from '@/components/settings/PermissionModePicker'
import { describeWorkspaceCheck, type RuntimeFields } from '@/components/agents/runtime-section'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { FOLDER_DEFAULT, FOLDER_LINE, FOLDER_TITLE, FOLDER_WORKTREE_ON, PERMISSION_MODE_LABEL } from './model-copy'
import type { SetRuntimeField } from './model-tab-model'
import { useWorkspaceCheck, type WorkspaceCheckRead } from './use-session-reads'
import { VERDICT_CLASS, WorkspaceFolderField } from './workspace-folder-field'

function folderLine(value: RuntimeFields): string {
  const folder = value.cli_working_directory.trim() || FOLDER_DEFAULT
  const worktree = value.cli_worktree ? [FOLDER_WORKTREE_ON] : []
  const mode = value.cli_permission_mode ? [`${PERMISSION_MODE_LABEL}: ${permissionModeLabel(value.cli_permission_mode)}`] : []
  return [folder, ...worktree, ...mode].join(', ')
}

function FolderSummary({ value, read }: { readonly value: RuntimeFields; readonly read: WorkspaceCheckRead }) {
  const verdict = value.cli_working_directory.trim() && read.check ? describeWorkspaceCheck(read.check) : null
  return (
    <>
      <span className="block break-words">{folderLine(value)}</span>
      {verdict && verdict.tone !== 'ok' && (
        <span className={`block break-words ${VERDICT_CLASS[verdict.tone]}`} data-testid="folder-warning">{verdict.text}</span>
      )}
    </>
  )
}

export interface FolderCardProps {
  readonly value: RuntimeFields
  readonly onChange: SetRuntimeField
  readonly canEdit: boolean
  readonly opening: CardOpening
  readonly unsaved: boolean
}

export function FolderCard({ value, onChange, canEdit, opening, unsaved }: FolderCardProps) {
  const read = useWorkspaceCheck(value.cli_working_directory)
  return (
    <SettingsCard title={FOLDER_TITLE} description={FOLDER_LINE} summary={<FolderSummary value={value} read={read} />}
      unsaved={unsaved} testId="model-card-folder" {...opening}>
      <WorkspaceFolderField value={value} onChange={onChange} canEdit={canEdit} read={read} />
    </SettingsCard>
  )
}
