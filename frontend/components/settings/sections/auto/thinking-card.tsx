'use client'

/**
 * PRD-293 US-205, US-404, D26 — Auto's thinking dial, as the thinking branch built it: Off, Low, Medium and High,
 * Off by default. It is open only once the catalogue says the level reaches Auto's model (the model shown, an
 * unsaved pick included). Otherwise it is locked at Off with its sentence: while the answer is read, when the
 * read failed (with Retry), when the model's provider takes no level, and while no model is chosen. What a save
 * sends for the level is the dial's own rule (`savedThinkingLevel`, in `payloadOf`).
 */
import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import {
  THINKING_CHECKING, THINKING_HELP, THINKING_LEVELS, THINKING_NO_MODEL, THINKING_READ_FAILED, THINKING_UNSUPPORTED,
  shownThinkingLevel,
} from '@/components/settings/orchestrator-settings-config'
import type { ThinkingSupport } from '@/components/settings/orchestrator-settings-config'
import { RETRY } from '@/components/shared/page/page-copy'
import { AutoCard } from './auto-card'
import { AutoRow, useAutoForm, useShown } from './auto-form-context'
import { Choice } from './controls'
import type { ThinkingSupportState } from './use-thinking-support'

const THINKING_PATH = 'thinking_level'

/** Why the dial is locked, for each answer that is not "supported". */
const LOCKED_NOTES: Readonly<Record<Exclude<ThinkingSupport, 'supported'>, string>> = {
  unsupported: THINKING_UNSUPPORTED,
  unknown: THINKING_CHECKING,
  failed: THINKING_READ_FAILED,
  'no-model': THINKING_NO_MODEL,
}

const LEVEL_OPTIONS = Object.entries(THINKING_LEVELS).map(([value, label]) => ({ value, label }))

export interface ThinkingCardProps {
  readonly opening: CardOpening
  readonly thinking: ThinkingSupportState
}

export function ThinkingCard({ opening, thinking }: ThinkingCardProps) {
  const form = useAutoForm()
  const stored = useShown(THINKING_PATH)
  const { support } = thinking
  const shown = shownThinkingLevel(typeof stored === 'string' ? stored : null, support)
  const note = support === 'supported' ? null : LOCKED_NOTES[support]
  return (
    <AutoCard id="thinking" opening={opening} summary={THINKING_LEVELS[shown]}>
      <AutoRow
        path={THINKING_PATH} help={THINKING_HELP} value={THINKING_LEVELS[shown]} lockedReason={note ?? undefined}
        control={(ids) => (
          <Choice ids={ids} options={LEVEL_OPTIONS} value={shown} onChange={(level) => form.edit(THINKING_PATH, level)} />
        )}
      >
        {note && form.readOnly && <p className="m-0 text-[12.5px] text-muted-foreground" data-testid="thinking-note">{note}</p>}
        {support === 'failed' && !form.readOnly && (
          <div className="flex">
            <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={thinking.retry}>{RETRY}</Button>
          </div>
        )}
      </AutoRow>
    </AutoCard>
  )
}
