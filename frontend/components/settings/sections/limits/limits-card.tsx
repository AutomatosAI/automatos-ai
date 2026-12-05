'use client'

/**
 * PRD-293 US-410 — the Limits card: the daily spend limit (with the spend bar) and the two request limits. The
 * card is one part of the section's draft: a typed change marks it "Unsaved", Save sends only the rows that
 * changed and a refusal (a request limit under 30, say) shows the server's sentence and keeps the change.
 */
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import type { BulkUpdateRequest, SystemSetting } from '@/lib/api/system-settings'
import {
  LIMITS_CARD_LINE, LIMITS_CARD_TITLE, LIMITS_PART_LABEL, LIMIT_SPECS, SPEND_SPEC,
} from './copy'
import type { RowRule } from './copy'
import { LimitRow } from './limit-row'
import { findRow, isResettable, rowName } from './install-rows'
import { RowResetDialog, useRowReset } from './reset-actions'
import { SpendBar } from './spend-bar'
import type { SpendRead } from './use-daily-spend'
import { useRowEdits } from './use-row-edits'

export const LIMITS_AREA_ID = 'limits'

const RULES: Readonly<Record<string, RowRule>> = Object.fromEntries(
  LIMIT_SPECS.map((spec) => [rowName(spec), { kind: spec.kind, appliesUnset: spec.whenUnset === 'applies' }]),
)
const LABELS: Readonly<Record<string, string>> = Object.fromEntries(LIMIT_SPECS.map((spec) => [rowName(spec), spec.label]))

export function limitLabel(row: SystemSetting): string {
  return LABELS[rowName(row)] ?? row.key
}

export interface LimitsCardProps {
  readonly rows: readonly SystemSetting[]
  readonly spend: SpendRead
  readonly readOnly: boolean
  readonly onSave: (updates: readonly BulkUpdateRequest[]) => Promise<void>
  readonly onReset: (rows: readonly SystemSetting[]) => Promise<void>
}

export function LimitsCard({ rows, spend, readOnly, onSave, onReset }: LimitsCardProps) {
  const edits = useRowEdits(rows, RULES)
  const reset = useRowReset(onReset)
  useDraftPart({
    id: LIMITS_AREA_ID, area: LIMITS_AREA_ID, label: LIMITS_PART_LABEL, dirty: edits.dirty,
    save: async () => {
      await onSave(edits.updates)
      edits.clear()
    },
    discard: edits.clear,
  })
  return (
    <SettingsCard alwaysOpen title={LIMITS_CARD_TITLE} description={LIMITS_CARD_LINE} unsaved={edits.dirty} testId="limits-card">
      {LIMIT_SPECS.map((spec) => {
        const row = findRow(rows, spec)
        if (!row) return null
        return (
          <LimitRow
            key={rowName(spec)} spec={spec} row={row} text={edits.textOf(row)} readOnly={readOnly}
            onChange={(text) => edits.change(row, text)} cleared={edits.isCleared(row)}
            onReset={!readOnly && isResettable(row) ? () => reset.ask(row) : undefined}
          >
            {spec === SPEND_SPEC && <SpendBar read={spend} />}
          </LimitRow>
        )
      })}
      <RowResetDialog reset={reset} labelOf={limitLabel} />
    </SettingsCard>
  )
}
