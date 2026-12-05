'use client'

/**
 * PRD-293 US-404 (PRD-121; PRD-263 US-017, US-054) — the weekly review, HARNESS as before: its mode is its only
 * control, one of the three that exist (Report only, Propose, Disabled), with what the chosen one does; no switch
 * and no schedule. A stored mode the list does not offer shows as Report only, which is how HARNESS runs it. When
 * the last review was filed, and its address, are in the side column (US-212).
 */
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { HARNESS_HELP_TEXT, HARNESS_MODE_OPTIONS, harnessModeOption } from '@/components/settings/orchestrator-settings-config'
import { AutoCard } from './auto-card'
import { AutoRow, useAutoForm, useShown } from './auto-form-context'
import { Choice } from './controls'

const MODE_PATH = 'harness.mode'
const MODE_OPTIONS = HARNESS_MODE_OPTIONS.map(({ value, label }) => ({ value, label }))

export function WeeklyReviewCard({ opening }: { readonly opening: CardOpening }) {
  const form = useAutoForm()
  const stored = useShown(MODE_PATH)
  const option = harnessModeOption(typeof stored === 'string' ? stored : undefined)
  return (
    <AutoCard id="review" opening={opening} summary={option.label}>
      <AutoRow
        path={MODE_PATH} help={HARNESS_HELP_TEXT} value={option.label}
        control={(ids) => (
          <Choice ids={ids} options={MODE_OPTIONS} value={option.value} onChange={(mode) => form.edit(MODE_PATH, mode)} />
        )}
      >
        <p className="m-0 rounded-lg bg-secondary/40 px-3 py-2.5 text-[12.5px] leading-normal text-muted-foreground" data-testid="review-mode-line">
          <strong className="font-semibold text-foreground">{option.label}:</strong> {option.description}
        </p>
      </AutoRow>
    </AutoCard>
  )
}
