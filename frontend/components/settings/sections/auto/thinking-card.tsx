'use client'

/**
 * PRD-293 US-205, US-404, D26 — Auto's thinking dial (`ThinkingLevelChoice`, the control an agent's Model tab uses too): Off, Low, Medium and High,
 * Off by default. It is open only once the catalogue says the level reaches Auto's model (the model shown, an
 * unsaved pick included). Otherwise it is locked at Off with its sentence: while the answer is read, when the
 * read failed (with Retry), when the model's provider takes no level, and while no model is chosen. What a save
 * sends for the level is the dial's own rule (`savedThinkingLevel`, in `payloadOf`).
 */
import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { THINKING_HELP } from '@/components/settings/orchestrator-settings-config'
import { RETRY } from '@/components/shared/page/page-copy'
import { AutoCard } from './auto-card'
import { AutoRow, useAutoForm, useShown } from './auto-form-context'
import { ThinkingLevelChoice, shownThinkingLabel, thinkingLockedNote } from './thinking-level-choice'
import type { ThinkingSupportState } from './use-thinking-support'

const THINKING_PATH = 'thinking_level'

export interface ThinkingCardProps {
  readonly opening: CardOpening
  readonly thinking: ThinkingSupportState
}

export function ThinkingCard({ opening, thinking }: ThinkingCardProps) {
  const form = useAutoForm()
  const stored = useShown(THINKING_PATH)
  const { support } = thinking
  const level = typeof stored === 'string' ? stored : null
  const shown = shownThinkingLabel(level, support)
  const note = thinkingLockedNote(support)
  return (
    <AutoCard id="thinking" opening={opening} summary={shown}>
      <AutoRow
        path={THINKING_PATH} help={THINKING_HELP} value={shown} lockedReason={note ?? undefined}
        control={(ids) => (
          <ThinkingLevelChoice ids={ids} level={level} support={support} onChange={(next) => form.edit(THINKING_PATH, next)} />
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
