'use client'

/**
 * PRD-293 US-410 — the Limits side column: what the three source chips mean, and Reset this section at the foot.
 * Nothing here takes part in Save.
 */
import { StateChip } from '@/components/settings/parts/chips'
import type { ChipTone } from '@/components/settings/parts/chips'
import { SideCard } from '@/components/settings/parts/section-frame'
import type { SystemSetting } from '@/lib/api/system-settings'
import { LIMIT_SPECS, SOURCES_TITLE, SOURCE_LINES } from './copy'
import { limitLabel } from './limits-card'
import { findRow, isResettable } from './install-rows'
import { ResetSectionAction } from './reset-actions'

const CHIP_TONES: Readonly<Record<string, ChipTone>> = { default: 'resting', here: 'warning', environment: 'info' }

export interface LimitsSideProps {
  readonly rows: readonly SystemSetting[]
  readonly readOnly: boolean
  readonly onReset: (rows: readonly SystemSetting[]) => Promise<void>
}

export function LimitsSide({ rows, readOnly, onReset }: LimitsSideProps) {
  const own = LIMIT_SPECS.map((spec) => findRow(rows, spec)).filter((row): row is SystemSetting => row !== undefined)
  return (
    <>
      <SideCard title={SOURCES_TITLE} testId="limits-sources">
        {SOURCE_LINES.map((entry) => (
          <div key={entry.id} className="flex flex-col items-start gap-1">
            <StateChip tone={CHIP_TONES[entry.id]}>{entry.chip}</StateChip>
            <p className="m-0 text-[12.5px] leading-normal text-muted-foreground">{entry.line}</p>
          </div>
        ))}
      </SideCard>
      {!readOnly && (
        <ResetSectionAction rows={own.filter(isResettable)} labelOf={limitLabel} sectionName="Limits" onReset={onReset} />
      )}
    </>
  )
}
