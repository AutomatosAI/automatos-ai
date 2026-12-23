'use client'

/**
 * PRD-315 8.3, D2 — Settings → Workspace → Appearance: what every member starts from. Two parts on one page of
 * closed cards, which come back as they were left:
 * - **The themes** (../themes/workspace-themes.tsx): what is installed, installing one, the theme settings and the
 *   pinned versions, each change saved at once.
 * - **The workspace look** (../look/): Studio's colours, fonts, shape and density for everyone, which groups are
 *   locked, and the one Save.
 *
 * Owners and admins change it; an editor or viewer reads every value and has no control (PRD-293 D29). Each part
 * reads for itself: one that is still out, or failed, leaves the other in use.
 */
import { useMemo } from 'react'

import { LAYERS_WORKSPACE } from '@/components/settings/sections/look/copy'
import { LOOK_CARDS, LookEditorFrame } from '@/components/settings/sections/look/look-editor-frame'
import { useWorkspaceLookWrite } from '@/components/settings/sections/look/use-look-write'
import {
  WorkspaceThemes, startOfThemesCard, themesCardIds, useWorkspaceThemes,
} from '@/components/settings/sections/themes/workspace-themes'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { MEMBERS_SEE_ONLY } from '@/components/settings/themes/theme-labels'
import { useCardState } from '@/components/shared/fold/use-card-state'
import { TO_MINE } from './copy'
import { HowSetCard } from './how-set-card'

const KEPT_AS = 'settings.workspace-appearance'
const HOW: readonly string[] = [LAYERS_WORKSPACE]
const HOW_FOR_A_READER: readonly string[] = [MEMBERS_SEE_ONLY, LAYERS_WORKSPACE]

export function WorkspaceAppearanceSection({ readOnly }: SectionBodyProps) {
  const themes = useWorkspaceThemes()
  const write = useWorkspaceLookWrite()
  const installs = themes.data?.installs
  const ids = useMemo(() => [...themesCardIds(installs ?? [], readOnly), ...LOOK_CARDS.workspace], [installs, readOnly])
  const cards = useCardState(ids, startOfThemesCard, KEPT_AS)
  return (
    <LookEditorFrame
      section="workspace-appearance" layer="workspace" readOnly={readOnly} write={write} cards={cards}
      themes={<WorkspaceThemes themes={themes} readOnly={readOnly} cards={cards} />}
      sideEnd={<HowSetCard lines={readOnly ? HOW_FOR_A_READER : HOW} to="appearance" linkText={TO_MINE} />}
    />
  )
}
