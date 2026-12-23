/**
 * PRD-294 §4.4 — what the reason dialog asks about (Make live a draft, Roll back to an earlier version, Reset to
 * default) and its words.
 */
import type { PromptVersion } from '@/lib/api/system-prompts'

import {
  MAKE_LIVE, RESET, RESET_DIALOG_LINE, RESET_DIALOG_TITLE, ROLL_BACK_CONFIRM, makeLiveLine, makeLiveTitle,
  rollBackLine, rollBackTitle,
} from './copy'

export type ReasonTarget =
  | { readonly action: 'make_live'; readonly version: PromptVersion }
  | { readonly action: 'roll_back'; readonly version: PromptVersion }
  | { readonly action: 'reset' }

export interface ReasonWords {
  readonly title: string
  readonly line: string
  readonly confirm: string
}

export function reasonWordsOf(target: ReasonTarget, liveNumber: number | null): ReasonWords {
  if (target.action === 'reset') return { title: RESET_DIALOG_TITLE, line: RESET_DIALOG_LINE, confirm: RESET }
  const number = target.version.version_number
  if (target.action === 'roll_back') {
    return { title: rollBackTitle(number), line: rollBackLine(number, liveNumber), confirm: ROLL_BACK_CONFIRM }
  }
  return { title: makeLiveTitle(number), line: makeLiveLine(number, liveNumber), confirm: MAKE_LIVE }
}
