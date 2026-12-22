'use client'

/**
 * PRD-293 US-406 (§4.2: Appearance → install, update, roll back, default, settings, pins) — Settings → Themes
 * (Workspace). Main column: the installed themes with a manager's actions, the workspace's theme settings, the pinned
 * versions. Side column: Install a theme (A-07d's upload with its signature file and package checks, reused as
 * the Marketplace uses it) and how members choose, with the way to Theme.
 *
 * Every change saves at once (each needs step-up on the server), so nothing takes part in a section Save and the
 * frame draws no Save bar. Two reads, `GET /api/themes/installed` and `GET /api/themes/settings`: until both answer
 * the loading shape, and when one fails the failed card with Retry, never an empty list. An editor or viewer reads
 * the list and every value as words, with no install, update, remove, default or settings control (D29).
 *
 * PRD-315 1.15: the cards of the main column open and close. They start closed, each with a line that says its
 * values, and come back as they were left.
 */
import { useMemo } from 'react'

import { SectionFrame, SideCard } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import { OpenCloseAll } from '@/components/settings/parts/settings-card'
import { useCardState } from '@/components/settings/parts/use-card-state'
import type { CardsStart } from '@/components/settings/parts/use-card-state'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { InstallTheme } from '@/components/settings/themes/install-theme'
import { MEMBERS_SEE_ONLY } from '@/components/settings/themes/theme-labels'
import { useWorkspace } from '@/components/workspace-provider'
import { useInstalledThemes, useThemeSettings } from '@/hooks/use-installed-themes'
import type { InstalledTheme, ThemeSettings } from '@/lib/api-client'
import { CHOOSE_LINK, CHOOSING_LINE, CHOOSING_TITLE, FAILED_DETAIL, INSTALL_TITLE } from './copy'
import { InstalledCard } from './installed-card'
import { SIDE_TEXT, SectionLink } from './section-link'
import { PinsCard, WorkspaceSettingsCard } from './settings-cards'
import { useThemeSettingsSave } from './use-theme-settings-save'

const LOADING_CARDS: LoadingCards = { main: 2, side: 2 }
const OWNER_ROLE = 'owner'

const KEPT_AS = 'settings.themes'
const INSTALLED_CARD = 'installed'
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

function startOf(cardId: string): CardsStart {
  return cardId.startsWith(WARNED_PREFIX) ? 'open' : 'closed'
}

interface ThemesColumnProps {
  readonly installs: readonly InstalledTheme[]
  readonly settings: ThemeSettings
  readonly readOnly: boolean
}

function ThemesMain({ installs, settings, readOnly }: ThemesColumnProps) {
  const save = useThemeSettingsSave()
  const isOwner = useWorkspace().workspace?.role === OWNER_ROLE
  const installedCard = installedCardId(installs)
  const ids = useMemo(() => [installedCard, SETTINGS_CARD, PINS_CARD], [installedCard])
  const cards = useCardState(ids, startOf, KEPT_AS)
  return (
    <>
      <OpenCloseAll cards={cards} />
      <InstalledCard installs={installs} settings={settings} readOnly={readOnly} opening={cards.bind(installedCard)} />
      <WorkspaceSettingsCard
        settings={settings} readOnly={readOnly} isOwner={isOwner} save={save} opening={cards.bind(SETTINGS_CARD)}
      />
      <PinsCard settings={settings} installs={installs} readOnly={readOnly} save={save} opening={cards.bind(PINS_CARD)} />
    </>
  )
}

function ThemesSide({ settings, readOnly }: Omit<ThemesColumnProps, 'installs'>) {
  return (
    <>
      <SideCard title={INSTALL_TITLE} testId="themes-install">
        {readOnly ? <p className={SIDE_TEXT}>{MEMBERS_SEE_ONLY}</p> : <InstallTheme settings={settings} />}
      </SideCard>
      <SideCard title={CHOOSING_TITLE} testId="themes-choosing">
        <p className={SIDE_TEXT}>{CHOOSING_LINE}</p>
        <SectionLink section="theme">{CHOOSE_LINK}</SectionLink>
      </SideCard>
    </>
  )
}

export function ThemesSection({ readOnly }: SectionBodyProps) {
  const installed = useInstalledThemes()
  const settingsRead = useThemeSettings()
  const installs = installed.data
  const settings = settingsRead.data
  const ready = installs !== undefined && settings !== undefined
  return (
    <SectionFrame
      section="themes" readOnly={readOnly} read={sectionReadOf([installed, settingsRead], FAILED_DETAIL)}
      loadingCards={LOADING_CARDS}
      main={ready ? <ThemesMain installs={installs} settings={settings} readOnly={readOnly} /> : null}
      side={ready ? <ThemesSide settings={settings} readOnly={readOnly} /> : null}
    />
  )
}
