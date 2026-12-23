'use client'

/**
 * PRD-293 §4.6, D24 — where a row's value comes from, one chip per row:
 *
 * - **Default**: nobody has set it (a resting chip).
 * - **Set here**: saved on the screen (a warning tint), with Reset, which goes back to the environment's value or
 *   the default.
 * - **Set by the environment**: from the install's environment (an info tint). The row stays editable; a save
 *   takes over, and the section's next read then says Set here. When the install locks such rows, the section
 *   draws the row locked with `LOCKED_BY_ENVIRONMENT`; the chip is the same.
 */
import { ResetLink, StateChip, type ChipTone } from '@/components/shared/fold/chips'
import { SOURCE_WORDS, type ValueSource } from './parts-copy'

const SOURCE_TONES: Readonly<Record<ValueSource, ChipTone>> = {
  default: 'resting',
  set_here: 'warning',
  environment: 'info',
}

export interface SourceChipProps {
  readonly source: ValueSource
  /** The row's label, for Reset's name. */
  readonly label: string
  /** Shown with Set here only. Absent (a reader's view, or a locked row): no Reset. */
  readonly onReset?: () => void
}

export function SourceChip({ source, label, onReset }: SourceChipProps) {
  return (
    <>
      <StateChip tone={SOURCE_TONES[source]} testId={`source-chip-${source}`}>{SOURCE_WORDS[source]}</StateChip>
      {source === 'set_here' && onReset && <ResetLink label={label} onReset={onReset} />}
    </>
  )
}
