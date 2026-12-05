'use client'

/**
 * PRD-293 US-404 — Settings → Auto (Workspace): Auto's model and thinking, its personality, acting on its own,
 * its heartbeat and its weekly review, under what Auto depends on; the side column holds the last heartbeat and
 * Run now (owners and admins, D28), the last weekly review (US-212) and Reset this section.
 *
 * Owners and admins change it. An editor or a viewer reads every card, row by row, with who can change it, and
 * gets no button and no Save bar (D29). The section frame draws loading, a failed first read with Retry (and then
 * no form, so a failed read is never saved over real settings), the one Save bar and the leave question.
 */
import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import { AutoMain } from './auto-form'
import { AutoSide } from './auto-side'
import { AUTO_CARDS } from './copy'
import { useAutoRead } from './use-auto-read'

/** One area of the draft per card. */
const AUTO_AREAS: readonly DraftArea[] = AUTO_CARDS.map((card) => ({ id: card.id, label: card.title }))
const LOADING_CARDS: LoadingCards = { main: 3, side: 2 }

export function AutoSection({ readOnly }: SectionBodyProps) {
  const auto = useAutoRead()
  const read = auto.data
  return (
    <SectionFrame
      section="auto" areas={AUTO_AREAS} readOnly={readOnly} read={auto.read} loadingCards={LOADING_CARDS}
      main={read ? <AutoMain read={read} readOnly={readOnly} onSave={auto.save} onReset={auto.reset} /> : null}
      side={read ? <AutoSide read={read} readOnly={readOnly} onReset={auto.reset} /> : null}
    />
  )
}
