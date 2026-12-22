'use client'

/**
 * PRD-293 US-406, PRD-315 8.3 — the themes part of Settings → Workspace → Appearance: the installed themes with a
 * manager's actions, Install a theme (the upload with its signature file and package checks, as the Marketplace uses
 * it), the workspace's theme settings and the pinned versions.
 *
 * Every change saves at once (each needs step-up on the server), so nothing here takes part in the page's Save. Two
 * reads, `GET /api/themes/installed` and `GET /api/themes/settings`: until both answer the loading shape, and when
 * one fails the failed card with Retry, never an empty list. An editor or viewer reads the list and every value as
 * words, with no install, update, remove, default or settings control (D29).
 *
 * PRD-315 1.15: the cards open and close. They start closed, each with a line that says its values.
 */
import { PartState } from '@/components/settings/parts/part-state'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { InstallTheme, uploadBlockedReason } from '@/components/settings/themes/install-theme'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening, CardState, CardsStart } from '@/components/shared/fold/use-card-state'
import { useWorkspace } from '@/components/workspace-provider'
import { useInstalledThemes, useThemeSettings } from '@/hooks/use-installed-themes'
import type { InstalledTheme, ThemeSettings } from '@/lib/api-client'
import { FAILED_DETAIL, INSTALL_LINE, INSTALL_SUMMARY, INSTALL_TITLE, PART_NAME } from './copy'
import { InstalledCard } from './installed-card'
import { PinsCard, WorkspaceSettingsCard } from './settings-cards'
import { useThemeSettingsSave } from './use-theme-settings-save'

const OWNER_ROLE = 'owner'
const LOADING_CARDS = 3

const INSTALLED_CARD = 'installed'
const INSTALL_CARD = 'install'
const SETTINGS_CARD = 'settings'
const PINS_CARD = 'pins'
const WARNED_PREFIX = `${INSTALLED_CARD}:warned:`

/**
 * The Installed card's id. While a theme in it was revoked it is a card of its own in memory, one per set of such
 * themes, and starts open: closing it is remembered for these, and another one opens it again.
 */
function installedCardId(installs: readonly InstalledTheme[]): string {
  const warned = installs.filter((install) => install.revoked !== null).map((install) => install.installId).sort()
  return warned.length > 0 ? `${WARNED_PREFIX}${warned.join('+')}` : INSTALLED_CARD
}

/** The themes' cards, in order. Only a person who may change them is offered Install a theme. */
export function themesCardIds(installs: readonly InstalledTheme[], readOnly: boolean): readonly string[] {
  return [installedCardId(installs), ...(readOnly ? [] : [INSTALL_CARD]), SETTINGS_CARD, PINS_CARD]
}

/** Closed, except the installed themes while one of them carries a warning. */
export function startOfThemesCard(cardId: string): CardsStart {
  return cardId.startsWith(WARNED_PREFIX) ? 'open' : 'closed'
}

/** The part's two reads: their state, and what they answered once both have. */
export interface WorkspaceThemesRead {
  readonly read: SectionRead
  readonly data: { readonly installs: readonly InstalledTheme[]; readonly settings: ThemeSettings } | null
}

export function useWorkspaceThemes(): WorkspaceThemesRead {
  const installed = useInstalledThemes()
  const settingsRead = useThemeSettings()
  const installs = installed.data
  const settings = settingsRead.data
  return {
    read: sectionReadOf([installed, settingsRead], FAILED_DETAIL),
    data: installs !== undefined && settings !== undefined ? { installs, settings } : null,
  }
}

/** Upload a theme. Closed, it says what it takes, or why this person cannot. */
function InstallThemeCard({ settings, opening }: { readonly settings: ThemeSettings; readonly opening: CardOpening }) {
  return (
    <SettingsCard
      title={INSTALL_TITLE} description={INSTALL_LINE} summary={uploadBlockedReason(settings) ?? INSTALL_SUMMARY}
      testId="themes-install" {...opening}
    >
      <div className="py-3"><InstallTheme settings={settings} /></div>
    </SettingsCard>
  )
}

interface ThemesCardsProps {
  readonly installs: readonly InstalledTheme[]
  readonly settings: ThemeSettings
  readonly readOnly: boolean
  readonly cards: CardState
}

function ThemesCards({ installs, settings, readOnly, cards }: ThemesCardsProps) {
  const save = useThemeSettingsSave()
  const isOwner = useWorkspace().workspace?.role === OWNER_ROLE
  return (
    <>
      <InstalledCard installs={installs} settings={settings} readOnly={readOnly} opening={cards.bind(installedCardId(installs))} />
      {!readOnly && <InstallThemeCard settings={settings} opening={cards.bind(INSTALL_CARD)} />}
      <WorkspaceSettingsCard
        settings={settings} readOnly={readOnly} isOwner={isOwner} save={save} opening={cards.bind(SETTINGS_CARD)}
      />
      <PinsCard settings={settings} installs={installs} readOnly={readOnly} save={save} opening={cards.bind(PINS_CARD)} />
    </>
  )
}

export interface WorkspaceThemesProps {
  readonly themes: WorkspaceThemesRead
  readonly readOnly: boolean
  readonly cards: CardState
}

/** The cards, or how far their reads are. */
export function WorkspaceThemes({ themes, readOnly, cards }: WorkspaceThemesProps) {
  if (themes.data === null) return <PartState name={PART_NAME} read={themes.read} cards={LOADING_CARDS} />
  return <ThemesCards {...themes.data} readOnly={readOnly} cards={cards} />
}
