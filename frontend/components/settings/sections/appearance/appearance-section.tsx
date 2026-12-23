'use client'

/**
 * PRD-315 8.3, D2 — Settings → You → Appearance: how Automatos looks for this person. Two parts on one page of
 * closed cards, which come back as they were left:
 * - **Your theme** (../theme/my-theme.tsx): a choice among the themes installed here, stored at once.
 * - **Your look** (../look/): Studio's colours, fonts, shape and density over the workspace look, with the one Save.
 *
 * Under an installed theme that theme has looks of its own, so the look part is a note that links to *Make it yours*
 * (/looks): Studio's look applies while the style is Studio (PRD-301 D5).
 *
 * Each part reads for itself: one that is still out, or failed, leaves the other in use.
 */
import { SectionFrame } from '@/components/settings/parts/section-frame'
import { SECTION_READY } from '@/components/settings/parts/section-read'
import { LAYERS_MINE } from '@/components/settings/sections/look/copy'
import { LOOK_CARDS, LookEditorFrame } from '@/components/settings/sections/look/look-editor-frame'
import { ThemeLooksNote } from '@/components/settings/sections/look/theme-looks-note'
import { useMyLookWrite } from '@/components/settings/sections/look/use-look-write'
import { MyTheme } from '@/components/settings/sections/theme/my-theme'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { MEMBERS_SEE_ONLY } from '@/components/settings/themes/theme-labels'
import { OpenCloseAll } from '@/components/shared/fold/settings-card'
import { useCardState } from '@/components/shared/fold/use-card-state'
import type { CardState } from '@/components/shared/fold/use-card-state'
import { useUiStyleOptional } from '@/contexts/ui-style-context'
import { isInstalledThemeStyle } from '@/lib/theme-host/registry'
import { TO_WORKSPACE } from './copy'
import { HowSetCard } from './how-set-card'

const KEPT_AS = 'settings.appearance'
const THEME_CARD = 'theme'
const CARDS_IN_STUDIO: readonly string[] = [THEME_CARD, ...LOOK_CARDS.mine]
const CARDS_UNDER_A_THEME: readonly string[] = [THEME_CARD]

const HOW_IN_STUDIO: readonly string[] = [MEMBERS_SEE_ONLY, LAYERS_MINE]
const HOW_UNDER_A_THEME: readonly string[] = [MEMBERS_SEE_ONLY]

interface PartsProps {
  readonly readOnly: boolean
  readonly cards: CardState
}

function UnderATheme({ readOnly, cards }: PartsProps) {
  return (
    <SectionFrame
      section="appearance" readOnly={readOnly} read={SECTION_READY}
      main={(
        <>
          <OpenCloseAll cards={cards} />
          <MyTheme readOnly={readOnly} opening={cards.bind(THEME_CARD)} />
          <ThemeLooksNote />
        </>
      )}
      side={<HowSetCard lines={HOW_UNDER_A_THEME} to="workspace-appearance" linkText={TO_WORKSPACE} />}
    />
  )
}

function InStudio({ readOnly, cards }: PartsProps) {
  const write = useMyLookWrite()
  return (
    <LookEditorFrame
      section="appearance" layer="mine" readOnly={readOnly} write={write} cards={cards}
      themes={<MyTheme readOnly={readOnly} opening={cards.bind(THEME_CARD)} />}
      sideEnd={<HowSetCard lines={HOW_IN_STUDIO} to="workspace-appearance" linkText={TO_WORKSPACE} />}
    />
  )
}

export function AppearanceSection({ readOnly }: SectionBodyProps) {
  const style = useUiStyleOptional()?.style
  const underATheme = style !== undefined && isInstalledThemeStyle(style)
  const cards = useCardState(underATheme ? CARDS_UNDER_A_THEME : CARDS_IN_STUDIO, 'closed', KEPT_AS)
  return underATheme ? <UnderATheme readOnly={readOnly} cards={cards} /> : <InStudio readOnly={readOnly} cards={cards} />
}
