'use client'

/**
 * PRD-293 §4.5 (Wave 4) — the frame every Settings section is drawn in, as agent-draft.tsx is the agent page's.
 * A section gives its id, its areas (one per card that takes part in Save), whether the person may only read
 * it, the state of its first read, its main column and its side column. The frame gives:
 * - the draft (`DraftProvider`) its cards register their unsaved parts with (`useDraftPart`);
 * - the leave question, naming the section, when the person leaves it with something unsaved; a move within
 *   the section (a query parameter, a hash, an item opened in place under its address) never asks, except to
 *   leave what the section's query opened (`pageKey`). In Settings the page's one question (`LeaveScope`, drawn
 *   by the shell) covers this draft and the Advanced card's together;
 * - the columns: the main column and a 296px side column with a 32px gap, side by side when the section's own
 *   width has room, stacked when it has not; one column when there is no side; cards 16px apart;
 * - the one Save bar, only when the person may edit and the section has something to save (fixed at the foot
 *   on a phone, as the shared bar is);
 * - while the first read is out, the loading shape; when it failed, the failed card with Retry, and then
 *   neither the form nor the Save bar: a failed load must never be saved over real settings.
 */
import { useMemo, type ReactNode } from 'react'

import { TabColumns } from '@/components/shared/page/columns'
import { DraftProvider } from '@/components/shared/page/draft/draft-registry'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import type { PageKeyRule, SamePageRule } from '@/components/shared/page/draft/leave-decision'
import { LeaveGuard } from '@/components/shared/page/draft/leave-guard'
import { SaveBar } from '@/components/shared/page/draft/save-bar'
import { LoadFailedCard, PageLoading } from '@/components/shared/page/load-states'
import { SETTINGS_HREF, settingsSection, settingsSectionHref } from '@/lib/settings/sections'
import type { SettingsSectionId } from '@/lib/settings/sections'
import type { SectionRead } from './section-read'

/** §4.5 and the design handoff: a 296px side column, 32px between the columns, 16px between cards. */
export const SECTION_COLUMNS = { sideBasis: '296px', gap: '32px', cardGap: '16px' } as const

export const SECTION_SAVE_BAR_TEST_ID = 'section-save-bar'
export const SECTION_LEAVE_DIALOG_TEST_ID = 'section-leave-dialog'

/** The bar runs across the section's body, whose padding (section-view.tsx) it takes back on a wide screen. */
const SAVE_BAR_PLACE = 'mt-8 md:-mx-8 md:px-8'

const NO_AREAS: readonly DraftArea[] = []

export interface LoadingCards {
  readonly main: number
  readonly side: number
}

const DEFAULT_LOADING_CARDS: LoadingCards = { main: 2, side: 0 }

/**
 * Settings' "same page" rule: this section's address, or any address under it (an item opened in place). A
 * query parameter or a hash on the same path never asks either (`asksBeforeLeaving`), unless the section names
 * what its query opens (`pageKey`). `/settings` itself is another page, and so is any move from it: on a wide screen
 * it shows the first section the person has, and the section's own address is another route, drawn afresh.
 */
export function sameSettingsSection(section: SettingsSectionId): SamePageRule {
  const own = settingsSectionHref(section)
  return (fromPath, toPath) => fromPath !== SETTINGS_HREF && (toPath === own || toPath.startsWith(`${own}/`))
}

export interface SectionFrameProps {
  /** The section: its address, and its name in the loading words, the failed card and the leave question. */
  readonly section: SettingsSectionId
  /** One per card that takes part in Save, in the section's order. A module constant. None: nothing to save. */
  readonly areas?: readonly DraftArea[]
  /** The person may read the section and change nothing (D29): no Save bar. The rows draw it themselves. */
  readonly readOnly: boolean
  /** The state of the section's first read (`sectionReadOf`). */
  readonly read: SectionRead
  /** What is edited and saved with the section's Save, card by card. Drawn only once the read is ready. */
  readonly main: ReactNode
  /** What is read once or done once; none of it takes part in Save. Left out: one column. */
  readonly side?: ReactNode
  /** The loading shape's cards in each column; two in the main and none in the side by default. */
  readonly loadingCards?: LoadingCards
  /**
   * What the section's query opens in place, where it opens one (Prompts: `?prompt=<slug>`): leaving it for
   * another (or for the list) with something unsaved asks, as leaving the section does. A module constant.
   */
  readonly pageKey?: PageKeyRule
}

type BodyProps = Pick<SectionFrameProps, 'read' | 'main' | 'side'> & {
  readonly name: string
  readonly loadingCards: LoadingCards
}

function FrameBody({ name, read, main, side, loadingCards }: BodyProps) {
  if (read.state === 'loading') {
    return <PageLoading name={name} mainCards={loadingCards.main} sideCards={loadingCards.side} columns={SECTION_COLUMNS} />
  }
  if (read.state === 'failed') {
    const failed = <LoadFailedCard name={name} detail={read.detail} onRetry={read.retry} />
    return <TabColumns {...SECTION_COLUMNS} main={failed} side={null} testId="section-columns" />
  }
  return <TabColumns {...SECTION_COLUMNS} main={main} side={side ?? null} testId="section-columns" />
}

export function SectionFrame(props: SectionFrameProps) {
  const { section, areas = NO_AREAS, readOnly, read, loadingCards = DEFAULT_LOADING_CARDS, pageKey } = props
  const name = settingsSection(section).label
  const samePage = useMemo(() => sameSettingsSection(section), [section])
  const canSave = !readOnly && read.state === 'ready' && areas.length > 0
  return (
    <DraftProvider areas={areas}>
      <LeaveGuard name={name} samePage={samePage} pageKey={pageKey} dialogTestId={SECTION_LEAVE_DIALOG_TEST_ID}>
        <div className="flex flex-col" data-testid="section-frame" data-section={section}>
          <FrameBody name={name} read={read} main={props.main} side={props.side} loadingCards={loadingCards} />
          {canSave && <SaveBar canEdit testId={SECTION_SAVE_BAR_TEST_ID} className={SAVE_BAR_PLACE} />}
        </div>
      </LeaveGuard>
    </DraftProvider>
  )
}

export interface SideCardProps {
  /** A short heading, drawn small, in mono capitals. */
  readonly title: string
  readonly children: ReactNode
  readonly testId?: string
}

/** A card of the side column: a fact, a last result, a test. Nothing in it takes part in Save. */
export function SideCard({ title, children, testId }: SideCardProps) {
  return (
    <section className="flex flex-col gap-2.5 rounded-lg border border-border bg-card px-[18px] py-4" data-testid={testId}>
      <h2 className="m-0 font-mono text-[10.5px] font-semibold uppercase leading-snug tracking-[0.1em] text-muted-foreground">
        {title}
      </h2>
      {children}
    </section>
  )
}
