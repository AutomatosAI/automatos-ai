'use client'

/**
 * PRD-239 S6c, PRD-293 US-411 — Session mode's two choices, each applied at once: how much a session asks before it
 * acts (the workspace's default permission mode; an agent may pick its own), and where a ticket runs when its agent
 * names no folder (the projects folder only once the stack has one). Read-only, each says the choice in words; so does
 * a closed card (PRD-315 1.15).
 */
import { PermissionModePicker, permissionModeLabel } from '@/components/settings/PermissionModePicker'
import type { PermissionMode } from '@/components/settings/PermissionModePicker'
import { RefusedLine, SavedWord } from '@/components/settings/parts/save-status'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import {
  FOLDER_LABEL, FOLDER_LINE, FOLDER_PROJECTS, FOLDER_PROJECTS_HELP, FOLDER_PROJECTS_UNSET, FOLDER_SESSIONS,
  FOLDER_SESSIONS_HELP, FOLDER_TITLE, MODE_LABEL, MODE_LINE, MODE_TITLE,
} from './copy'
import type { DefaultFolder, SessionModeSettings, SessionSettingChange } from './session-mode-state'
import { useInstantChoice } from './use-instant-choice'

interface ChoiceCardProps {
  readonly settings: SessionModeSettings
  readonly readOnly: boolean
  readonly onSave: (change: SessionSettingChange) => Promise<void>
  readonly opening: CardOpening
}

export function PermissionModeCard({ settings, readOnly, onSave, opening }: ChoiceCardProps) {
  const choice = useInstantChoice<PermissionMode>(settings.permission_mode, (mode) => onSave({ permission_mode: mode }))
  return (
    <SettingsCard
      title={MODE_TITLE} description={MODE_LINE} summary={permissionModeLabel(choice.shown)} testId="permission-mode" {...opening}
    >
      {readOnly ? (
        <SettingRow label={MODE_LABEL} readOnly value={permissionModeLabel(settings.permission_mode)} />
      ) : (
        <div className="flex flex-col gap-2 py-4 text-[13px] text-muted-foreground">
          <PermissionModePicker value={choice.shown} disabled={choice.save.phase === 'saving'} onChange={choice.choose} />
          <SavedWord save={choice.save} />
          <RefusedLine save={choice.save} />
        </div>
      )}
    </SettingsCard>
  )
}

interface FolderOptionProps {
  readonly value: DefaultFolder
  readonly label: string
  readonly help: string
  readonly checked: boolean
  readonly disabled: boolean
  readonly onChoose: (value: DefaultFolder) => void
}

function FolderOption({ value, label, help, checked, disabled, onChoose }: FolderOptionProps) {
  return (
    <label className="flex items-start gap-2" data-testid={`default-folder-${value}`}>
      <input type="radio" name="default-folder" className="mt-0.5" checked={checked} disabled={disabled} onChange={() => onChoose(value)} />
      <span><span className="text-foreground">{label}</span>: {help}</span>
    </label>
  )
}

export function DefaultFolderCard({ settings, readOnly, onSave, opening }: ChoiceCardProps) {
  const choice = useInstantChoice<DefaultFolder>(settings.default_folder, (folder) => onSave({ default_folder: folder }))
  const saving = choice.save.phase === 'saving'
  const hasProjects = Boolean(settings.local_projects_dir)
  const word = choice.shown === 'projects' ? FOLDER_PROJECTS : FOLDER_SESSIONS
  return (
    <SettingsCard title={FOLDER_TITLE} description={FOLDER_LINE} summary={word} testId="default-folder" {...opening}>
      {readOnly ? (
        <SettingRow label={FOLDER_LABEL} readOnly value={word} />
      ) : (
        <div className="flex flex-col gap-2 py-4 text-[13px] text-muted-foreground" role="radiogroup" aria-label={FOLDER_LABEL}>
          <FolderOption
            value="projects" label={hasProjects ? FOLDER_PROJECTS : FOLDER_PROJECTS + FOLDER_PROJECTS_UNSET}
            help={FOLDER_PROJECTS_HELP} checked={choice.shown === 'projects'} disabled={saving || !hasProjects}
            onChoose={choice.choose}
          />
          <FolderOption
            value="sessions" label={FOLDER_SESSIONS} help={FOLDER_SESSIONS_HELP}
            checked={choice.shown === 'sessions'} disabled={saving} onChoose={choice.choose}
          />
          <SavedWord save={choice.save} />
          <RefusedLine save={choice.save} />
        </div>
      )}
    </SettingsCard>
  )
}
