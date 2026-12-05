'use client'

/**
 * PRD-293 US-403 (§4.2: Appearance → choosing a theme, opting in) — Settings → Theme (You): every member chooses how
 * Automatos looks for them among the themes installed in this workspace. Three reads, all a member may make:
 * `GET /api/themes/installed`, `GET /api/themes/active` (the choice now) and `GET /api/themes/settings` (whether
 * members may choose). Until they answer, the loading shape; when one fails, the failed card with Retry, never an
 * empty list. A choice is stored at once through the app's one chooser, so the frame draws no Save bar. The side
 * column says who installs themes, and takes a manager to Themes.
 */
import { SectionFrame, SideCard } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import { SIDE_TEXT, SectionLink } from '@/components/settings/sections/themes/section-link'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { MEMBERS_SEE_ONLY } from '@/components/settings/themes/theme-labels'
import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import { useWorkspace } from '@/components/workspace-provider'
import { useActiveThemeChoice, useInstalledThemes, useThemeSettings } from '@/hooks/use-installed-themes'
import { FAILED_DETAIL, INSTALLING_TITLE, MANAGE_LINK } from './copy'
import { ThemeChoiceCard } from './theme-choice-card'

const LOADING_CARDS: LoadingCards = { main: 1, side: 1 }

function InstallingCard() {
  const isManager = isWorkspaceManager(useWorkspace().workspace?.role)
  return (
    <SideCard title={INSTALLING_TITLE} testId="theme-installing">
      <p className={SIDE_TEXT}>{MEMBERS_SEE_ONLY}</p>
      {isManager && <SectionLink section="themes">{MANAGE_LINK}</SectionLink>}
    </SideCard>
  )
}

export function ThemeSection({ readOnly }: SectionBodyProps) {
  const installed = useInstalledThemes()
  const active = useActiveThemeChoice()
  const settingsRead = useThemeSettings()
  const installs = installed.data
  const choice = active.data
  const settings = settingsRead.data
  const ready = installs !== undefined && choice !== undefined && settings !== undefined
  return (
    <SectionFrame
      section="theme" readOnly={readOnly} read={sectionReadOf([installed, active, settingsRead], FAILED_DETAIL)}
      loadingCards={LOADING_CARDS}
      main={ready ? (
        <ThemeChoiceCard installs={installs} choice={choice} membersMayChoose={settings.membersMayChoose} readOnly={readOnly} />
      ) : null}
      side={ready ? <InstallingCard /> : null}
    />
  )
}
