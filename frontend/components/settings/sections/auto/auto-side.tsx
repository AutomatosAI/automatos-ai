'use client'

/**
 * PRD-293 US-404, US-212, D28 — Auto's side column, from facts the reads already carry; nothing here takes part
 * in Save.
 * - The last heartbeat and Run now: owners and admins only (D28); a reader's page neither draws nor reads them.
 * - The last weekly review: when it was filed and a link to it, from the read of Auto's settings (US-212).
 * - Reset this section, at the foot: owners and admins; its confirm lists every changed setting a reset can take
 *   back, needs the tick, and resets them one by one through the one-setting reset (US-207).
 */
import Link from 'next/link'

import { DangerAction } from '@/components/settings/parts/danger-action'
import { SideCard } from '@/components/settings/parts/section-frame'
import type { AutoSettingPath } from '@/lib/settings/auto-settings'
import { resettableChanged } from './auto-values'
import type { AutoRead } from './auto-values'
import {
  LAST_REVIEW, NOTHING_TO_RESET, NO_REVIEW_YET, OPEN_THE_REVIEW, RESET_CONFIRM, RESET_SECTION, RESET_SECTION_LINE,
  REVIEW_NOT_READ, resetIntro, reviewDayLine, rowLabel,
} from './copy'
import { LastHeartbeatCard } from './last-heartbeat-card'

const LINE_CLASS = 'm-0 text-[12.5px] leading-normal text-muted-foreground'

function LastReviewCard({ read }: { readonly read: AutoRead }) {
  const review = read.weekly_review
  const day = review?.last_at ? reviewDayLine(review.last_at) : null
  return (
    <SideCard title={LAST_REVIEW} testId="last-review">
      {review === null && <p className={LINE_CLASS}>{REVIEW_NOT_READ}</p>}
      {review !== null && !day && <p className={LINE_CLASS}>{NO_REVIEW_YET}</p>}
      {day && <p className="m-0 text-[13.5px] font-medium text-foreground">{day}</p>}
      {day && review?.href && (
        <Link href={review.href} className="text-[12.5px] font-medium text-foreground underline underline-offset-[3px]">
          {OPEN_THE_REVIEW}
        </Link>
      )}
    </SideCard>
  )
}

interface ResetSectionProps {
  readonly read: AutoRead
  readonly onReset: (path: AutoSettingPath) => Promise<void>
}

function ResetSection({ read, onReset }: ResetSectionProps) {
  const paths = resettableChanged(read)
  const confirm = { ...RESET_CONFIRM, intro: resetIntro(paths.length), changes: paths.map(rowLabel) }
  const resetAll = async () => {
    for (const path of paths) await onReset(path)
  }
  return (
    <DangerAction
      title={RESET_SECTION} description={paths.length > 0 ? RESET_SECTION_LINE : NOTHING_TO_RESET}
      actionLabel={RESET_SECTION} confirm={confirm} onConfirm={resetAll} disabled={paths.length === 0}
      testId="auto-reset-section"
    />
  )
}

export interface AutoSideProps extends ResetSectionProps {
  readonly readOnly: boolean
}

export function AutoSide({ read, readOnly, onReset }: AutoSideProps) {
  return (
    <>
      {!readOnly && <LastHeartbeatCard heartbeatOn={read.heartbeat.enabled === true} />}
      <LastReviewCard read={read} />
      {!readOnly && <ResetSection read={read} onReset={onReset} />}
    </>
  )
}
