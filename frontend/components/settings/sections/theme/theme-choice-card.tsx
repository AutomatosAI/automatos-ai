'use client'

/**
 * PRD-293 US-403 — the installed themes, each with "Use this theme" or "In use". Choosing goes through the one
 * chooser the theme menu, ⌘K and the Marketplace share (`choose-install.tsx`): a private version this person has not
 * opted in to opens the opt-in dialog first, with the server's wording; once stored, the page reloads into the
 * theme. A revoked theme that is switched off cannot be chosen. When members may not choose, no choice is offered
 * and the card says who decides (§4.10). Closed, it says which theme is in use (PRD-315 8.3).
 */
import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON, StateChip } from '@/components/shared/fold/chips'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { ITEM_LIST_CLASS, LockedLine, ThemeItem } from '@/components/settings/sections/themes/theme-item'
import { useChooseInstall } from '@/components/settings/themes/choose-install'
import { USE_THEME } from '@/components/settings/themes/installed-row'
import { IN_USE, NO_INSTALLS, isDisabled } from '@/components/settings/themes/theme-labels'
import type { InstalledTheme } from '@/lib/api-client'
import { APPEARANCE_ANCHORS } from '@/lib/settings/sections'
import { CHOICE_LINE, CHOICE_LOCKED, CHOICE_TITLE, choiceSummary } from './copy'

interface ChoiceControlProps {
  readonly install: InstalledTheme
  readonly inUse: boolean
  /** No choice is offered: the person only reads, or members may not choose. */
  readonly closed: boolean
  readonly choosing: boolean
  readonly onUse: (install: InstalledTheme) => void
}

function ChoiceControl({ install, inUse, closed, choosing, onUse }: ChoiceControlProps) {
  if (inUse) return <StateChip tone="resting" testId="theme-in-use">{IN_USE}</StateChip>
  if (closed) return null
  return (
    <Button
      type="button" variant="outline" className={OUTLINE_BUTTON}
      disabled={choosing || isDisabled(install)} onClick={() => onUse(install)}
    >
      {USE_THEME}
    </Button>
  )
}

export interface ThemeChoiceCardProps {
  readonly installs: readonly InstalledTheme[]
  /** The person's current choice here, as the server holds it ('studio', 'classic' or an install id). */
  readonly choice: string | null
  readonly membersMayChoose: boolean
  readonly readOnly: boolean
  readonly opening: CardOpening
}

export function ThemeChoiceCard({ installs, choice, membersMayChoose, readOnly, opening }: ThemeChoiceCardProps) {
  const { chooseInstall, choosing } = useChooseInstall()
  const closed = readOnly || !membersMayChoose
  return (
    <SettingsCard
      title={CHOICE_TITLE} description={CHOICE_LINE} summary={choiceSummary(installs, choice, membersMayChoose)}
      id={APPEARANCE_ANCHORS.theme} testId="theme-choice" {...opening}
    >
      {installs.length === 0 ? (
        <p className="m-0 py-4 text-[13px] text-muted-foreground" data-testid="theme-none">{NO_INSTALLS}</p>
      ) : (
        <ul className={ITEM_LIST_CLASS}>
          {installs.map((install) => (
            <ThemeItem
              key={install.installId} install={install}
              actions={(
                <ChoiceControl install={install} inUse={choice === install.installId} closed={closed}
                  choosing={choosing} onUse={chooseInstall} />
              )}
            />
          ))}
        </ul>
      )}
      {!membersMayChoose && <LockedLine testId="theme-choice-locked">{CHOICE_LOCKED}</LockedLine>}
    </SettingsCard>
  )
}
