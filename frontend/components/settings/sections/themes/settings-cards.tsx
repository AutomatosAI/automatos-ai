'use client'

/**
 * PRD-293 US-406 — the workspace's theme settings (A-07e), each saved at once with only the key that changed:
 * private code uploads (locked when the platform switched them off), members choosing their own theme, who may
 * install (the owner's to change: the server needs the owner's right for either side of the change), and a pinned
 * version per install (locked for a person "who may install" leaves out). A reader sees each value in words. Closed,
 * each card says its values in one line (PRD-315 1.15).
 */
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { SwitchRow } from '@/components/settings/parts/switch-row'
import { PINS_NOTE, themeName } from '@/components/settings/themes/theme-labels'
import type { InstalledTheme, ThemePinState, ThemeSettings } from '@/lib/api-client'
import {
  INSTALL_ROLE_HELP, INSTALL_ROLE_LABEL, INSTALL_ROLE_LABELS, MEMBERS_CHOOSE_HELP, MEMBERS_CHOOSE_LABEL, NOT_PINNED,
  OWNER_ONLY_ROLE, PINS_TITLE, PLATFORM_OFF_LOCK, PRIVATE_UPLOADS_LABEL, SETTINGS_LINE, SETTINGS_TITLE,
  installLockedLine, pinsSummary, privateUploadsHelp, settingsSummary, versionLine,
} from './copy'
import { InstantSelectRow } from './instant-select-row'
import type { SaveThemeSettings } from './use-theme-settings-save'

export interface WorkspaceSettingsCardProps {
  readonly settings: ThemeSettings
  readonly readOnly: boolean
  /** The person is the workspace's owner, who alone may change who installs. */
  readonly isOwner: boolean
  readonly save: SaveThemeSettings
  readonly opening: CardOpening
}

export function WorkspaceSettingsCard({ settings, readOnly, isOwner, save, opening }: WorkspaceSettingsCardProps) {
  const roles = settings.installRoles.map((role) => ({ value: role, label: INSTALL_ROLE_LABELS[role] ?? role }))
  return (
    <SettingsCard
      title={SETTINGS_TITLE} description={SETTINGS_LINE} summary={settingsSummary(settings)} testId="theme-settings" {...opening}
    >
      <SwitchRow
        label={PRIVATE_UPLOADS_LABEL} help={privateUploadsHelp(settings)} checked={settings.privateUploads.effective !== 'off'}
        onSave={(on) => save({ privateUploads: on ? 'on' : 'off' })} readOnly={readOnly}
        lockedReason={settings.privateUploads.platform === 'off' ? PLATFORM_OFF_LOCK : undefined} testId="theme-private-uploads"
      />
      <SwitchRow
        label={MEMBERS_CHOOSE_LABEL} help={MEMBERS_CHOOSE_HELP} checked={settings.membersMayChoose}
        onSave={(on) => save({ membersMayChoose: on })} readOnly={readOnly} testId="theme-members-may-choose"
      />
      <InstantSelectRow
        label={INSTALL_ROLE_LABEL} help={INSTALL_ROLE_HELP} value={settings.installRole} options={roles}
        onSave={(installRole) => save({ installRole })} readOnly={readOnly}
        lockedReason={isOwner ? undefined : OWNER_ONLY_ROLE} testId="theme-install-role"
      />
    </SettingsCard>
  )
}

function pinName(pin: ThemePinState, installs: readonly InstalledTheme[]): string {
  const install = installs.find((candidate) => candidate.installId === pin.installId)
  return install ? themeName(install) : pin.themeId
}

function pinOptions(pin: ThemePinState) {
  return [{ value: '', label: NOT_PINNED }, ...pin.pinnableVersions.map((version) => ({ value: version, label: version }))]
}

export interface PinsCardProps {
  readonly settings: ThemeSettings
  readonly installs: readonly InstalledTheme[]
  readonly readOnly: boolean
  readonly save: SaveThemeSettings
  readonly opening: CardOpening
}

/** One row per install: its pinned version, or Not pinned. Nothing is drawn while no install can be pinned. */
export function PinsCard({ settings, installs, readOnly, save, opening }: PinsCardProps) {
  if (settings.pins.length === 0) return null
  const locked = settings.canInstall ? undefined : installLockedLine(settings.installRole)
  return (
    <SettingsCard title={PINS_TITLE} description={PINS_NOTE} summary={pinsSummary(settings)} testId="theme-pins" {...opening}>
      {settings.pins.map((pin) => (
        <InstantSelectRow
          key={pin.installId} label={pinName(pin, installs)} help={versionLine(pin.version)} keyName={pin.themeId}
          value={pin.pinnedVersion ?? ''} options={pinOptions(pin)} readOnly={readOnly} lockedReason={locked}
          onSave={(version) => save({ pins: [{ installId: pin.installId, version: version || null }] })}
          testId={`theme-pin-${pin.installId}`}
        />
      ))}
    </SettingsCard>
  )
}
