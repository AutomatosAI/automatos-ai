/**
 * PRD-300 US-230 (D22, decided by the owner, 11 Dec 2026) — a `List`'s `tones`: which status words are good, a
 * warning or bad. The map is written in the page, never bound: a source gives an item its status word only, and the
 * page says what that word means. An item takes the tone of its status when the status is text and equals a word of
 * the map once both are folded (`foldedWord`); the whole word must match, never a part of it or a pattern. A status
 * that is a number, true or false is never toned, and a word the map does not hold keeps the neutral chip. Pure.
 */
import { STATUS_TONES, STATUS_WORD_MAX, type StatusTone } from '@/lib/a2ui/limits'
import { isRecord, isString } from '@/lib/described-pages/guards'

/** One entry of a `List`'s `tones`. */
export interface ToneEntry {
  readonly status: string
  readonly tone: StatusTone
}

/** A word shows something: a letter, a figure, a mark or a symbol (the server's label check). */
const SHOWS_SOMETHING = /[\p{L}\p{N}\p{P}\p{S}]/u
const CONTROL = /\p{Cc}/u

/**
 * A status word as two are compared: spaces trimmed from both ends, then `toLowerCase`, with no locale, so every
 * browser folds alike. The server folds the same way (kinds.py `folded_word`: `strip`, a byte order mark off the ends
 * as `trim` takes one, then `str.lower`): the two
 * agree on plain ASCII, so the server's refusal of a word listed twice and the browser's match cannot disagree there.
 */
export function foldedWord(text: string): string {
  return text.trim().toLowerCase()
}

/** True for one of the three tones. */
export function isStatusTone(value: unknown): value is StatusTone {
  return STATUS_TONES.some((tone) => tone === value)
}

/** True for a status word the catalogue takes: 1 to 60 characters (as the server counts them), that show something. */
export function isStatusWord(text: string): boolean {
  const length = Array.from(text).length
  return length >= 1 && length <= STATUS_WORD_MAX && SHOWS_SOMETHING.test(text) && !CONTROL.test(text)
}

/** True when no two entries hold the same status word, compared folded. */
export function wordsAreDistinct(entries: readonly { readonly status: string }[]): boolean {
  const folded = entries.map((entry) => foldedWord(entry.status))
  return new Set(folded).size === folded.length
}

/** The entries of a `List`'s `tones` as written in the page; none when it holds no list. An entry off its shape is skipped. */
export function tonesOf(value: unknown): readonly ToneEntry[] {
  if (!Array.isArray(value)) return []
  return value.flatMap((entry: unknown) =>
    isRecord(entry) && isString(entry.status) && isStatusTone(entry.tone) ? [{ status: entry.status, tone: entry.tone }] : [],
  )
}

/** The tone of an item's `status`, or null: only text whose folded words equal an entry's whole word takes a tone. */
export function toneOfStatus(status: unknown, tones: readonly ToneEntry[]): StatusTone | null {
  if (typeof status !== 'string') return null
  const folded = foldedWord(status)
  return tones.find((entry) => foldedWord(entry.status) === folded)?.tone ?? null
}
