'use client'

/**
 * PRD-293 US-410 — Settings → Icons (Platform, the operator's): the icon style, chosen at once, and the icon of
 * each place in the menu and on the platform's things, saved with the section's one Save. The side column says
 * how many places have an icon and who sees them. Both values are the install's own.
 *
 * The example of a section with a form (PRD-293 §4.5): it reads, then hands its main and side columns to the
 * section frame, which draws loading, a failed read, the Save bar and the leave question.
 */
import { SectionFrame, SideCard } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { FACTS_LINE, FACTS_TITLE, ICON_GROUPS, assignedLine } from './copy'
import { IconMappingCards } from './icon-mapping-cards'
import { assignedIn } from './icon-mappings'
import type { IconMappings } from './icon-mappings'
import { IconStyleCard } from './icon-style-card'
import { useIconsRead } from './use-icons-read'

/** The section's areas: the four cards of the icon list, which take part in Save. */
const ICON_AREAS: readonly DraftArea[] = ICON_GROUPS.map((group) => ({ id: group.id, label: group.title }))
const LOADING_CARDS: LoadingCards = { main: 3, side: 1 }

function IconsFacts({ saved }: { readonly saved: IconMappings }) {
  const { assigned, of } = assignedIn(ICON_GROUPS, saved)
  return (
    <SideCard title={FACTS_TITLE} testId="icons-facts">
      <p className="m-0 text-[13.5px] font-medium text-foreground">{assignedLine(assigned, of)}</p>
      <p className="m-0 text-[13px] leading-normal text-muted-foreground">{FACTS_LINE}</p>
    </SideCard>
  )
}

export function IconsSection({ readOnly }: SectionBodyProps) {
  const icons = useIconsRead()
  const { mappings, style } = icons
  const ready = mappings !== undefined && style !== undefined
  return (
    <SectionFrame
      section="icons" areas={ICON_AREAS} readOnly={readOnly} read={icons.read} loadingCards={LOADING_CARDS}
      main={ready ? (
        <>
          <IconStyleCard active={style} readOnly={readOnly} onSave={icons.saveStyle} />
          <IconMappingCards saved={mappings} readOnly={readOnly} onSave={icons.saveMappings} />
        </>
      ) : null}
      side={ready ? <IconsFacts saved={mappings} /> : null}
    />
  )
}
