/**
 * PRD-293 US-406 — the words of the themes part of Settings → Workspace → Appearance: the installed themes and what a
 * manager does to them, installing one, and the workspace's theme settings. The badges' words and the package checks'
 * words stay in `components/settings/themes/theme-labels.ts`, which the Marketplace shares.
 */
import { WHO_INSTALLS } from '@/components/settings/themes/install-theme'
import type { InstalledTheme, ThemeSettings } from '@/lib/api-client'

/** The part, where it says that it is loading or did not load. */
export const PART_NAME = 'Themes'

export const INSTALLED_TITLE = 'Themes in this workspace'
export const INSTALLED_LINE = 'Every theme added to this workspace. Each member chooses among them in their own Appearance.'

export const MAKE_DEFAULT = 'Make default'
export const CLEAR_DEFAULT = 'Clear default'
export const REVIEW_UPDATE = 'Review update'
export const ROLL_BACK = 'Roll back'
export const UNINSTALL = 'Remove'
export const CONFIRM_UNINSTALL = 'Confirm remove'

export const SETTINGS_TITLE = 'Theme settings'
export const SETTINGS_LINE = 'Whether private code may be uploaded, whether members choose their own theme, and who adds themes.'
export const PRIVATE_UPLOADS_LABEL = 'Private theme uploads'
export const PRIVATE_UPLOADS_HELP = 'Lets owners and admins upload theme code nobody reviewed.'
export const PLATFORM_OFF_LOCK = 'Switched off for the whole platform; a workspace can’t turn it on.'
export const MEMBERS_CHOOSE_LABEL = 'Members choose their own theme'
export const MEMBERS_CHOOSE_HELP = 'Off: everyone sees the workspace default.'
export const INSTALL_ROLE_LABEL = 'Who may add themes'
export const INSTALL_ROLE_HELP = 'Add, update, roll back and pin.'
/** The server's rule (services/themes/settings.py `_check_rights`): a change of who installs needs the owner. */
export const OWNER_ONLY_ROLE = 'Only the workspace owner can change who may add themes.'

/** `installRole` as the API names it (services/themes/settings.py INSTALL_ROLE_CHOICES), in words. */
export const INSTALL_ROLE_LABELS: Readonly<Record<string, string>> = {
  admins: 'Owners and admins',
  owner: 'The owner only',
}

export const PINS_TITLE = 'Pinned versions'
export const NOT_PINNED = 'Not pinned'

export const INSTALL_TITLE = 'Add a theme'
export const INSTALL_LINE =
  'Upload a theme’s .autotheme file. A private theme runs code nobody at Automatos reviewed, so each member opts in to it before it runs for them.'
/** The closed card's line. */
export const INSTALL_SUMMARY = 'Upload a .autotheme file'

/** What keeps working while the section could not be read. */
export const FAILED_DETAIL = 'The themes in this workspace keep running as they are.'

export function versionLine(version: string | null): string | null {
  return version ? `Version ${version}` : null
}

/** The mark of an install held on one version. */
export function pinnedTo(version: string): string {
  return `Pinned to ${version}`
}

/** Why this person sees no Review update, Roll back or pin: the workspace's "who may install". */
export function installLockedLine(installRole: string): string {
  return `In this workspace only ${WHO_INSTALLS[installRole] ?? WHO_INSTALLS.owner} adds, updates, rolls back and pins themes.`
}

/** The closed Installed card's line (PRD-315 1.15): "3 themes, 1 update"; a revoked theme is said too. */
export function installedSummary(installs: readonly InstalledTheme[]): string {
  if (installs.length === 0) return 'No themes added'
  const updates = installs.filter((install) => install.pendingPackageId !== null).length
  const revoked = installs.filter((install) => install.revoked !== null).length
  return [
    installs.length === 1 ? '1 theme' : `${installs.length} themes`,
    ...(updates > 0 ? [updates === 1 ? '1 update' : `${updates} updates`] : []),
    ...(revoked > 0 ? [`${revoked} with a warning`] : []),
  ].join(', ')
}

/** The closed Theme settings card's line: "Members may choose, admins install". */
export function settingsSummary(settings: ThemeSettings): string {
  const choosing = settings.membersMayChoose ? 'Members may choose' : 'Members see the workspace default'
  return `${choosing}, ${settings.installRole === 'admins' ? 'admins add themes' : 'only the owner adds themes'}`
}

/** The closed Pinned versions card's line: "1 pinned". */
export function pinsSummary(settings: ThemeSettings): string {
  const pinned = settings.pins.filter((pin) => pin.pinnedVersion !== null).length
  return pinned === 0 ? 'None pinned' : `${pinned} pinned`
}

/** The help of "Private theme uploads": what it does, what applies now and where that comes from. */
export function privateUploadsHelp(settings: ThemeSettings): string {
  const { privateUploads } = settings
  if (privateUploads.platform === 'off') return PRIVATE_UPLOADS_HELP
  const from = privateUploads.source === 'default' ? `the default (${privateUploads.default})` : 'set for this workspace'
  return `${PRIVATE_UPLOADS_HELP} Now ${privateUploads.effective}, from ${from}.`
}
