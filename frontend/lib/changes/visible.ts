/**
 * PRD-316 §4.3 — text as the person must see it before signing: nothing in it hidden.
 *
 * Unicode has characters that show as nothing, or that turn the text around them back to front. In a change they
 * could make the page read differently from what is applied, so each is written out as its code.
 */

/** Control, format, private and unassigned characters, those meant to be ignored, and every space but the plain one. */
const HIDDEN = /[\p{Cc}\p{Cf}\p{Co}\p{Cn}\p{Default_Ignorable_Code_Point}\p{Z}]/gu
const KEPT = new Set([' ', '\n', '\t'])

export function visible(text: string): string {
  return text.replace(HIDDEN, (char) =>
    KEPT.has(char) ? char : `\\u{${(char.codePointAt(0) ?? 0).toString(16).toUpperCase()}}`)
}
