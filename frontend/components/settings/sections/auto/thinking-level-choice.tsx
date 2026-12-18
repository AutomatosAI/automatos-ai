'use client'

/**
 * PRD-293 US-205, D26 as the owner amended it on 18 Dec 2026 — the thinking level control, one for every
 * place that sets a level: Settings → Auto (`ThinkingCard`) and an agent's Model tab (`ThinkingLevelField`).
 * Off, Low, Medium and High, Off by default. It shows the stored level only while the catalogue says the level
 * reaches the model (`supported`); otherwise it shows Off, and `thinkingLockedNote` says why it is locked.
 */
import type { RowIds } from '@/components/settings/parts/setting-row'
import {
  THINKING_CHECKING, THINKING_LEVELS, THINKING_NO_MODEL, THINKING_READ_FAILED, THINKING_UNSUPPORTED,
  shownThinkingLevel,
} from '@/components/settings/orchestrator-settings-config'
import type { ThinkingSupport } from '@/components/settings/orchestrator-settings-config'
import { Choice } from './controls'

/** Why the control is locked, for each answer that is not "supported". */
const LOCKED_NOTES: Readonly<Record<Exclude<ThinkingSupport, 'supported'>, string>> = {
  unsupported: THINKING_UNSUPPORTED,
  unknown: THINKING_CHECKING,
  failed: THINKING_READ_FAILED,
  'no-model': THINKING_NO_MODEL,
}

const LEVEL_OPTIONS = Object.entries(THINKING_LEVELS).map(([value, label]) => ({ value, label }))

/** The sentence a locked control shows, or null while it is open. */
export function thinkingLockedNote(support: ThinkingSupport): string | null {
  return support === 'supported' ? null : LOCKED_NOTES[support]
}

/** The level's words, as the control shows it ("Off" while it is locked). */
export function shownThinkingLabel(stored: string | null | undefined, support: ThinkingSupport): string {
  return THINKING_LEVELS[shownThinkingLevel(stored, support)]
}

export interface ThinkingLevelChoiceProps {
  readonly ids: RowIds
  /** The stored (or edited) level. */
  readonly level: string | null | undefined
  readonly support: ThinkingSupport
  readonly onChange: (level: string) => void
}

export function ThinkingLevelChoice({ ids, level, support, onChange }: ThinkingLevelChoiceProps) {
  return <Choice ids={ids} options={LEVEL_OPTIONS} value={shownThinkingLevel(level, support)} onChange={onChange} />
}
