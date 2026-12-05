'use client'

/**
 * PRD-293 US-410, US-203 — Settings → Logging (Platform, the operator's): the log level, saved with the section's
 * Save and applied within about a minute, and the log format, which only the environment sets, shown read-only
 * with its running value. Reset this section takes the level back when it was set here.
 */
import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import { findRow, isResettable, useInstallRows } from '../limits/install-rows'
import { ResetSectionAction } from '../limits/reset-actions'
import {
  FAILED_DETAIL, FORMAT_KEY, LEVEL_KEY, LOGGING_CARD_TITLE, LOGGING_CATEGORY,
} from './copy'
import { LOGGING_AREA_ID, LoggingCard, loggingLabel } from './logging-card'

const LEVEL = { category: LOGGING_CATEGORY, key: LEVEL_KEY }
const FORMAT = { category: LOGGING_CATEGORY, key: FORMAT_KEY }
const WANTED = [LEVEL, FORMAT]
const AREAS: readonly DraftArea[] = [{ id: LOGGING_AREA_ID, label: LOGGING_CARD_TITLE }]
const LOADING_CARDS: LoadingCards = { main: 1, side: 1 }

export function LoggingSection({ readOnly }: SectionBodyProps) {
  const installRows = useInstallRows('logging', WANTED, FAILED_DETAIL)
  const level = installRows.rows && findRow(installRows.rows, LEVEL)
  const format = installRows.rows && findRow(installRows.rows, FORMAT)
  const ready = level && format
  return (
    <SectionFrame
      section="logging" areas={AREAS} readOnly={readOnly} read={installRows.read} loadingCards={LOADING_CARDS}
      main={ready ? (
        <LoggingCard level={level} format={format} readOnly={readOnly} onSave={installRows.save} onReset={installRows.reset} />
      ) : null}
      side={ready && !readOnly ? (
        <ResetSectionAction
          rows={[level].filter(isResettable)} labelOf={loggingLabel} sectionName="Logging settings" onReset={installRows.reset}
        />
      ) : null}
    />
  )
}
