/**
 * PRD-300 US-230 (D22, decided by the owner, 11 Dec 2026) — a list's status colours changed by hand, pure, of the
 * same form as ./edit.ts' edits (`(message, …) => {message, refused}`). A status word is added with its tone, its
 * word or its tone changed, or removed. A word is kept trimmed. Each edit keeps what the server takes: at most 12
 * words, each 1 to 60 characters that show something, each once as ./status-tones.ts folds them, and a tone of the
 * three. The last word removed takes the `tones` property with it, so a list with no colours holds none.
 */
import { TONES_MAX, type StatusTone } from '@/lib/a2ui/limits'
import { changePart, type Edited } from './edit'
import {
  NOT_A_LIST_TONES,
  NO_SUCH_TONE,
  STATUS_WORD_LENGTH,
  TONES_FULL,
  statusWordListed,
} from './labels'
import { foldedWord, isStatusTone, isStatusWord, tonesOf, type ToneEntry } from './status-tones'
import type { PageComponent, PageMessage } from './types'

const LIST = 'List'

/** The list with `tones` in place of its own; with none, the property goes. */
function withTones(component: PageComponent, tones: readonly ToneEntry[]): PageComponent {
  const { tones: _old, ...rest } = component
  const kept: PageComponent = { ...rest, id: component.id, component: component.component }
  return tones.length === 0 ? kept : { ...kept, tones }
}

/** True when `tones` has an entry at `index`. */
function has(tones: readonly ToneEntry[], index: number): boolean {
  return Number.isInteger(index) && index >= 0 && index < tones.length
}

/** The sentence that refuses `word` beside the other entries, or null. */
function wordRefusal(word: string, others: readonly ToneEntry[]): string | null {
  if (!isStatusWord(word)) return STATUS_WORD_LENGTH
  const folded = foldedWord(word)
  return others.some((entry) => foldedWord(entry.status) === folded) ? statusWordListed(word) : null
}

/** The edit of a list's tones: refused for a part that is not a list, else `check` and `change` on its entries. */
function changeTones(
  message: PageMessage,
  id: string,
  check: (tones: readonly ToneEntry[]) => string | null,
  change: (tones: readonly ToneEntry[]) => readonly ToneEntry[],
): Edited {
  return changePart(
    message,
    id,
    (component) => (component.component === LIST ? check(tonesOf(component.tones)) : NOT_A_LIST_TONES),
    (component) => withTones(component, change(tonesOf(component.tones))),
  )
}

/** Adds the status word `status` with its `tone`, at the end. */
export function addStatusTone(message: PageMessage, id: string, status: string, tone: StatusTone): Edited {
  const word = status.trim()
  return changeTones(
    message,
    id,
    (tones) => {
      if (tones.length >= TONES_MAX) return TONES_FULL
      return isStatusTone(tone) ? wordRefusal(word, tones) : NO_SUCH_TONE
    },
    (tones) => [...tones, { status: word, tone }],
  )
}

/** The word of the entry at `index`. */
export function setStatusWord(message: PageMessage, id: string, index: number, status: string): Edited {
  const word = status.trim()
  return changeTones(
    message,
    id,
    (tones) => (has(tones, index) ? wordRefusal(word, tones.filter((_entry, at) => at !== index)) : NO_SUCH_TONE),
    (tones) => tones.map((entry, at) => (at === index ? { ...entry, status: word } : entry)),
  )
}

/** The tone of the entry at `index`. */
export function setStatusTone(message: PageMessage, id: string, index: number, tone: StatusTone): Edited {
  return changeTones(
    message,
    id,
    (tones) => (has(tones, index) && isStatusTone(tone) ? null : NO_SUCH_TONE),
    (tones) => tones.map((entry, at) => (at === index ? { ...entry, tone } : entry)),
  )
}

/** Removes the entry at `index`. */
export function removeStatusTone(message: PageMessage, id: string, index: number): Edited {
  return changeTones(
    message,
    id,
    (tones) => (has(tones, index) ? null : NO_SUCH_TONE),
    (tones) => tones.filter((_entry, at) => at !== index),
  )
}
