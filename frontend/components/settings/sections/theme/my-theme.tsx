'use client'

/**
 * PRD-293 US-403, PRD-315 8.3 — the theme part of Settings → You → Appearance: every member chooses how Automatos
 * looks for them among the themes installed in this workspace. Three reads, all a member may make:
 * `GET /api/themes/installed`, `GET /api/themes/active` (the choice now) and `GET /api/themes/settings` (whether
 * members may choose). Until they answer, the loading shape; when one fails, the failed card with Retry, never an
 * empty list. A choice is stored at once through the app's one chooser, so it takes no part in the page's Save.
 */
import { PartState } from '@/components/settings/parts/part-state'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { useActiveThemeChoice, useInstalledThemes, useThemeSettings } from '@/hooks/use-installed-themes'
import { FAILED_DETAIL, PART_NAME } from './copy'
import { ThemeChoiceCard } from './theme-choice-card'

export interface MyThemeProps {
  readonly readOnly: boolean
  readonly opening: CardOpening
}

export function MyTheme({ readOnly, opening }: MyThemeProps) {
  const installed = useInstalledThemes()
  const active = useActiveThemeChoice()
  const settingsRead = useThemeSettings()
  const installs = installed.data
  const choice = active.data
  const settings = settingsRead.data
  if (installs === undefined || choice === undefined || settings === undefined) {
    return <PartState name={PART_NAME} read={sectionReadOf([installed, active, settingsRead], FAILED_DETAIL)} />
  }
  return (
    <ThemeChoiceCard
      installs={installs} choice={choice} membersMayChoose={settings.membersMayChoose} readOnly={readOnly} opening={opening}
    />
  )
}
